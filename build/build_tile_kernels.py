#!/usr/bin/env python3
"""Build pure-Python tile_kernels wheel with upstream commit hash version."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from common import load_manifest, package_version, replace_exact, run


def build(src_dir: Path, out_dir: Path, patch_rev: str = "") -> Path:
    manifest = load_manifest()
    spec = manifest["packages"]["tile-kernels"]
    commit = subprocess.check_output(["git", "-C", str(src_dir), "rev-parse", "HEAD"], text=True).strip()
    version = package_version(manifest, spec["base_version"], commit, patch_rev, spec=spec)

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="build-tilekernels-") as tmp:
        checkout = Path(tmp) / "src"
        shutil.copytree(src_dir, checkout, ignore=shutil.ignore_patterns(".git", "build", "*.egg-info"))

        # Pin a static version in pyproject.toml so `--no-build-isolation` does not
        # silently fall back to 0.0.0 when setuptools-scm is absent in the container.
        pyproject = checkout / "pyproject.toml"
        ptext = pyproject.read_text(encoding="utf-8")
        ptext = replace_exact(
            ptext,
            'requires = ["setuptools", "wheel", "setuptools-scm>=8"]',
            'requires = ["setuptools", "wheel"]',
            context="tile_kernels build-system requires",
        )
        ptext = replace_exact(
            ptext,
            '[tool.setuptools_scm]\nversion_file = "tile_kernels/_version.py"\n\n',
            "",
            context="tile_kernels setuptools_scm table",
        )
        ptext = replace_exact(
            ptext,
            'dynamic = ["version"]',
            f'version = "{version}"',
            context="tile_kernels version",
        )
        pyproject.write_text(ptext, encoding="utf-8")

        (checkout / "tile_kernels" / "_version.py").write_text(
            f'__version__ = version = {version!r}\n',
            encoding="utf-8",
        )

        run(
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", str(out_dir), "."],
            cwd=checkout,
        )

    expected = out_dir / f"tile_kernels-{version}-py3-none-any.whl"
    if not expected.is_file():
        found = sorted(p.name for p in out_dir.glob("tile_kernels-*.whl"))
        raise RuntimeError(f"Expected wheel {expected.name}, found: {found}")
    print(f"Built wheel: {expected}", flush=True)
    return expected


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--patch-rev", default="")
    args = p.parse_args()
    build(args.src.resolve(), args.out.resolve(), args.patch_rev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
