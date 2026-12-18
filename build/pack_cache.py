#!/usr/bin/env python3
"""Pack dg_jit, tilelang, and ep_jit precompiled caches into a PyPI wheel and optional tarball."""

import argparse
import base64
import hashlib
import json
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from common import MANIFEST_PATH, cache_version, cann_baseline, load_manifest


def _record_line(arcname: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={digest},{len(data)}"


def _iter_cache_files(dg_dir: Path, tl_dir: Path, ep_dir: Path) -> list[tuple[str, Path]]:
    """Return deterministic sorted (relative_cache_path, source_path) entries."""
    entries: list[tuple[str, Path]] = [
        ("dg_jit/manifest.json", dg_dir / "manifest.json"),
        ("ep_jit/manifest.json", ep_dir / "manifest.json"),
    ]
    for prefix, base in (("dg_jit/cache", dg_dir / "cache"), ("ep_jit/cache", ep_dir / "cache")):
        for path in sorted(base.rglob("*")):
            if path.is_file():
                entries.append((f"{prefix}/{path.relative_to(base).as_posix()}", path))
    for path in sorted(tl_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(tl_dir)
        if ".staging" in rel.parts:
            continue
        entries.append((f"tilelang/{rel.as_posix()}", path))
    return sorted(entries, key=lambda x: x[0])


def _pack_wheel(
    *,
    pkg_name: str,
    import_name: str,
    version: str,
    plat: str,
    bundle_manifest: dict,
    files: list[tuple[str, Path]],
    wheel_out_dir: Path,
) -> Path:
    dist_name = pkg_name.replace("-", "_")
    wheel_tag = f"py3-none-{plat}"
    wheel_path = wheel_out_dir / f"{dist_name}-{version}-{wheel_tag}.whl"
    wheel_out_dir.mkdir(parents=True, exist_ok=True)

    dist_info = f"{dist_name}-{version}.dist-info"
    init_py = (
        f'"""Precompiled DG_JIT, TILELANG, and EP_JIT caches for Ascend 950 (A5)."""\n\n'
        f"from pathlib import Path\n\n"
        f'__version__ = "{version}"\n'
        f'CACHE_DIR = Path(__file__).resolve().parent / "cache"\n'
        f'DG_JIT_DIR = CACHE_DIR / "dg_jit"\n'
        f'TILELANG_DIR = CACHE_DIR / "tilelang"\n'
        f'EP_JIT_DIR = CACHE_DIR / "ep_jit"\n'
    ).encode("utf-8")
    manifest_bytes = (json.dumps(bundle_manifest, indent=2) + "\n").encode("utf-8")
    metadata_bytes = (
        "Metadata-Version: 2.1\n"
        f"Name: {pkg_name}\n"
        f"Version: {version}\n"
        "Summary: Precompiled DG_JIT, TILELANG, and EP_JIT caches for DeepSeek-V4.1-Flash on Ascend 950 (A5)\n"
        "Requires-Python: >=3.12\n"
    ).encode("utf-8")
    wheel_meta_bytes = (
        "Wheel-Version: 1.0\n"
        "Generator: deep-build pack_cache.py\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {wheel_tag}\n"
    ).encode("utf-8")

    records: list[str] = []
    with tempfile.TemporaryDirectory(prefix=".pack-wheel-", dir=wheel_out_dir) as tmp:
        stage_whl = Path(tmp) / wheel_path.name
        with ZipFile(stage_whl, "w", compression=ZIP_DEFLATED) as zf:
            def _write_bytes(arcname: str, data: bytes) -> None:
                zf.writestr(arcname, data)
                records.append(_record_line(arcname, data))

            _write_bytes(f"{import_name}/__init__.py", init_py)
            _write_bytes(f"{import_name}/cache/manifest.json", manifest_bytes)
            for rel, src in files:
                _write_bytes(f"{import_name}/cache/{rel}", src.read_bytes())
            _write_bytes(f"{dist_info}/METADATA", metadata_bytes)
            _write_bytes(f"{dist_info}/WHEEL", wheel_meta_bytes)
            record_arc = f"{dist_info}/RECORD"
            records.append(f"{record_arc},,")
            zf.writestr(record_arc, ("\n".join(records) + "\n").encode("utf-8"))
        os.replace(stage_whl, wheel_path)
    return wheel_path


def _pack_tarball(
    *,
    tarball: Path,
    bundle_manifest: dict,
    files: list[tuple[str, Path]],
) -> Path:
    tarball.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pack-cache-", dir=tarball.parent) as tmp:
        tmp_dir = Path(tmp)
        meta_tmp = tmp_dir / "manifest.json"
        meta_tmp.write_text(json.dumps(bundle_manifest, indent=2) + "\n", encoding="utf-8")
        stage_tar = tmp_dir / tarball.name
        with tarfile.open(stage_tar, "w:gz") as tf:
            tf.add(meta_tmp, arcname="manifest.json")
            for rel, src in files:
                tf.add(src, arcname=rel)
        os.replace(stage_tar, tarball)
    return tarball


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dg-dir", type=Path, required=True)
    p.add_argument("--tl-dir", type=Path, required=True)
    p.add_argument("--ep-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None, help="Optional output directory or .tar.gz path")
    p.add_argument("--wheel-out", type=Path, default=None, help="Output directory for deep-jit-cache-a5 .whl")
    p.add_argument("--bisheng-version", default=None, help="Override bisheng version string (useful when repacking)")
    p.add_argument("--patch-rev", default="", help="Optional patch revision overriding manifest.json")
    p.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = p.parse_args()

    if args.out is None and args.wheel_out is None:
        raise ValueError("Provide at least one of --wheel-out or --out")

    repo_manifest = load_manifest(args.manifest.resolve())
    release_tag = repo_manifest["release_tag"]
    cache_pkg = repo_manifest["cache_package"]
    version = cache_version(repo_manifest, args.patch_rev)
    cann_version, cann_build = cann_baseline(repo_manifest)
    target_meta = {**repo_manifest["target"], "cann": cann_version, "cann_build": cann_build}

    dg_dir = args.dg_dir.resolve()
    tl_dir = args.tl_dir.resolve()
    ep_dir = args.ep_dir.resolve()

    dg_manifest = json.loads((dg_dir / "manifest.json").read_text(encoding="utf-8"))
    tl_manifest = json.loads((tl_dir / "manifest.json").read_text(encoding="utf-8"))
    ep_manifest = json.loads((ep_dir / "manifest.json").read_text(encoding="utf-8"))

    bisheng_ver = args.bisheng_version
    if not bisheng_ver:
        bisheng_ver = subprocess.check_output(["bisheng", "--version"], text=True).strip().splitlines()[0]

    bundle_manifest = {
        "release_tag": release_tag,
        "cache_package": {**cache_pkg, "version": version},
        "target": target_meta,
        "model_profile": repo_manifest["model_profile"],
        "bisheng_version": bisheng_ver,
        "upstream_commits": {pkg: spec["commit"] for pkg, spec in repo_manifest["packages"].items()},
        "deepinfer_commit": repo_manifest["packages"]["flash-mla-ascend"]["deepinfer_commit"],
        "counts": {
            "dg_jit": dg_manifest["kernel_count"],
            "tilelang": tl_manifest["aibin_count"],
            "ep_jit": ep_manifest["kernel_count"],
            "total": dg_manifest["kernel_count"] + tl_manifest["aibin_count"] + ep_manifest["kernel_count"],
        },
        "dg_jit_families": dg_manifest.get("kernel_counts_by_family", {}),
        "tilelang_groups": tl_manifest.get("compiled_groups", {}),
        "ep_jit_dp_sizes": ep_manifest.get("covered_dp_sizes", []),
    }

    files = _iter_cache_files(dg_dir, tl_dir, ep_dir)

    if args.wheel_out is not None:
        whl = _pack_wheel(
            pkg_name=cache_pkg["name"],
            import_name=cache_pkg["import_name"],
            version=version,
            plat=repo_manifest["target"]["manylinux_plat"],
            bundle_manifest=bundle_manifest,
            files=files,
            wheel_out_dir=args.wheel_out.resolve(),
        )
        size_mb = whl.stat().st_size / (1024 * 1024)
        print(
            f"Packed JIT cache wheel {whl.name} ({size_mb:.2f} MiB): "
            f"dg_jit={bundle_manifest['counts']['dg_jit']}, "
            f"tilelang={bundle_manifest['counts']['tilelang']}, "
            f"ep_jit={bundle_manifest['counts']['ep_jit']} "
            f"(total={bundle_manifest['counts']['total']})",
            flush=True,
        )

    if args.out is not None:
        out = args.out.resolve()
        tarball = out if out.suffix == ".gz" else out / f"dsv41_jit_cache-{release_tag}.tar.gz"
        _pack_tarball(tarball=tarball, bundle_manifest=bundle_manifest, files=files)
        size_mb = tarball.stat().st_size / (1024 * 1024)
        print(
            f"Packed unified JIT cache tarball {tarball.name} ({size_mb:.2f} MiB): "
            f"total={bundle_manifest['counts']['total']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
