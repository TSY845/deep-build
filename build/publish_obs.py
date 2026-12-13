#!/usr/bin/env python3
"""Publish built wheels from dist/release to Huawei OBS for the Ascend PyPI mirror.

Object layout (root-level package directories)::

    pypi/packages/ascend/repos/pypi/<normalized-project>/<wheel-file>

The Huawei mirror then serves::

    https://repo.huaweicloud.com/ascend/repos/pypi/<normalized-project>/
"""

import argparse
import hashlib
import os
import re
from pathlib import Path

DEFAULT_BUCKET = "ascend-artifcat-packages"
DEFAULT_ENDPOINT = "https://obs.cn-north-4.myhuaweicloud.com"
DEFAULT_PREFIX = "pypi/packages/ascend/repos/pypi"


def env_or(name: str, default: str) -> str:
    """Return an environment value, treating an empty string as unset."""
    return (os.environ.get(name) or "").strip() or default


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_project(wheel: Path) -> str:
    """Return the PEP 503 normalized project name from a wheel filename."""
    dist = wheel.name.split("-", 1)[0]
    return re.sub(r"[-_.]+", "-", dist).lower()


def load_sha256sums(dist: Path) -> dict[str, str]:
    """Parse an optional SHA256SUMS file next to the wheels."""
    sums: dict[str, str] = {}
    sums_file = dist / "SHA256SUMS"
    if not sums_file.is_file():
        return sums
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            sums[parts[1].lstrip("*")] = parts[0].lower()
    return sums


def object_key(prefix: str, project: str, filename: str) -> str:
    return f"{prefix.rstrip('/')}/{project}/{filename}"


def _head_headers(head) -> dict[str, str]:
    """Flatten the raw ``(name, value)`` header list of an esdk-obs HeadObject result."""
    return {str(k).lower(): str(v) for k, v in (getattr(head, "header", None) or [])}


def remote_size(head) -> int | None:
    """Content length of the remote object (``contentLength`` is not an allowed SDK attr)."""
    raw = _head_headers(head).get("content-length")
    try:
        return int(raw) if raw is not None else None
    except ValueError:
        return None


def remote_sha256(head) -> str | None:
    """sha256 stored in the object's user metadata, if the upload recorded one."""
    headers = _head_headers(head)
    # esdk-obs-python strips the x-obs-meta- prefix and exposes user metadata directly as "sha256".
    for name in ("x-obs-meta-sha256", "x-amz-meta-sha256", "sha256"):
        if name in headers:
            return headers[name].strip().lower()
    return None


def existing_object_action(head, size: int, digest: str, overwrite: bool, key: str = "") -> str:
    """Decide what to do with an object that already exists: ``upload`` or ``skip``.

    Raises SystemExit when the remote content differs or cannot be verified, so a
    stale wheel is never silently kept in place.
    """
    label = f"{key}: " if key else ""
    if overwrite:
        return "upload"
    rsize = remote_size(head)
    rsha = remote_sha256(head)
    if rsize is not None and rsize != size:
        raise SystemExit(
            f"{label}object already exists with a different size "
            f"(remote={rsize}, local={size}); use --overwrite to replace it"
        )
    if rsha == digest:
        return "skip"
    if rsha is None:
        raise SystemExit(
            f"{label}object already exists but carries no sha256 metadata, so its content "
            "cannot be verified; use --overwrite if you intend to replace it"
        )
    raise SystemExit(
        f"{label}object already exists with the same size but a different sha256 "
        f"(remote={rsha}, local={digest}); use --overwrite to replace it"
    )


def collect_wheels(dist: Path) -> list[tuple[Path, str, str]]:
    """Return (wheel, normalized project, sha256) entries, validating SHA256SUMS."""
    wheels = sorted(dist.glob("*.whl"))
    if not wheels:
        raise SystemExit(f"No wheels found in {dist}")
    sums = load_sha256sums(dist)
    items: list[tuple[Path, str, str]] = []
    for wheel in wheels:
        digest = sha256_file(wheel)
        expected = sums.get(wheel.name)
        if sums and expected is None:
            raise SystemExit(f"{wheel.name} is missing from SHA256SUMS")
        if expected is not None and expected != digest:
            raise SystemExit(f"SHA256 mismatch for {wheel.name}: {digest} != {expected}")
        items.append((wheel, canonical_project(wheel), digest))
    return items


def object_exists(client, bucket: str, key: str):
    """Return ``(True, head)`` if the object exists, ``(False, None)`` only on HTTP 404.

    Any other status (403, 500, 503) or transport exception raises ``SystemExit`` so
    an unreadable object is never mistaken for absent and silently overwritten.
    """
    try:
        head = client.headObject(bucket, key)
    except Exception as exc:
        raise SystemExit(f"HEAD failed for {key}: {exc}") from exc
    status = getattr(head, "status", None)
    if status == 404:
        return False, None
    if isinstance(status, int) and 200 <= status < 300:
        return True, head
    msg = getattr(head, "errorMessage", "") or ""
    raise SystemExit(f"HEAD failed for {key}: HTTP {status} {msg}".strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("dist/release"))
    parser.add_argument("--bucket", default=env_or("OBS_BUCKET", DEFAULT_BUCKET))
    parser.add_argument("--endpoint", default=env_or("OBS_ENDPOINT", DEFAULT_ENDPOINT))
    parser.add_argument("--prefix", default=env_or("OBS_PYPI_PREFIX", DEFAULT_PREFIX))
    parser.add_argument("--dry-run", action="store_true", help="Print the upload plan without contacting OBS")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing object whose content differs")
    args = parser.parse_args()

    dist = args.dist.resolve()
    items = collect_wheels(dist)

    for wheel, project, _ in items:
        target = object_key(args.prefix, project, wheel.name)
        print(f"{'[dry-run] ' if args.dry_run else ''}{wheel.name} -> {target}")
    if args.dry_run:
        return 0

    access_key = os.environ.get("OBS_ACCESS_KEY_ID")
    secret_key = os.environ.get("OBS_SECRET_ACCESS_KEY")
    if not access_key or not secret_key:
        raise SystemExit("OBS_ACCESS_KEY_ID / OBS_SECRET_ACCESS_KEY are required")

    # Imported lazily so --dry-run works without esdk-obs-python installed.
    from obs import ObsClient

    client = ObsClient(access_key_id=access_key, secret_access_key=secret_key, server=args.endpoint)
    uploaded = 0
    skipped = 0
    try:
        for wheel, project, digest in items:
            key = object_key(args.prefix, project, wheel.name)
            size = wheel.stat().st_size
            exists, head = object_exists(client, args.bucket, key)
            if exists and existing_object_action(head, size, digest, args.overwrite, key) == "skip":
                print(f"skip (exists, identical sha256): {key}")
                skipped += 1
                continue
            # The Python SDK's putFile is a single PUT (no partSize/taskNum).
            # The largest wheel here is far below OBS's 5 GB single-object limit.
            resp = client.putFile(
                args.bucket,
                key,
                str(wheel),
                metadata={"sha256": digest},
            )
            if resp.status >= 300:
                raise SystemExit(f"Upload failed for {key}: {resp.status} {resp.errorMessage}")
            print(f"uploaded: {key} ({size / (1024 * 1024):.1f} MiB)")
            uploaded += 1
    finally:
        client.close()

    print(f"Done: uploaded={uploaded}, skipped={skipped}, total={len(items)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
