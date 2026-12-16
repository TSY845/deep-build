#!/usr/bin/env python3
"""Install the pinned build toolchain described by manifest.json.

`target.torch`, `target.torch_npu` and `target.tilelang` are the single source of
truth, so CI never hardcodes versions. The same pins are asserted by
`scripts/build_all.sh` before any wheel is built.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from common import MANIFEST_PATH, load_manifest

# torch is not on the Huawei index and torch-npu is not on PyPI, so both indexes
# are needed. `tilelang` and the build tools come from PyPI.
EXTRA_INDEX_URLS = (
    "https://download.pytorch.org/whl/cpu",
    "https://repo.huaweicloud.com/ascend/repos/pypi/nightly",
)
BUILD_TOOLS = (
    # Pinned because manylinux_2_35 policy support is version sensitive.
    "auditwheel==6.8.2",
    "patchelf",
    # Upstream setup.py imports scripts/generate_pyi.py during the metadata
    # phase, which needs a tree-sitter grammar plus the core runtime.
    "tree-sitter==0.25.2",
    "tree-sitter-cpp==0.23.4",
)


def requirements(manifest: dict) -> list[str]:
    target = manifest["target"]
    return [
        f"torch=={target['torch']}",
        # A plain == also matches +dev builds on the nightly index, which
        # fail the exact distribution version check in build_all.sh.
        f"torch-npu==={target['torch_npu']}",
        f"tilelang=={target['tilelang']}",
    ]


def pip_command(reqs: list[str]) -> list[str]:
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir"]
    for url in EXTRA_INDEX_URLS:
        cmd += ["--extra-index-url", url]
    return cmd + list(reqs) + list(BUILD_TOOLS)


def verify(manifest: dict) -> None:
    import tilelang
    import torch
    import torch_npu

    target = manifest["target"]
    assert torch.compiled_with_cxx11_abi(), "torch must be built with CXX11_ABI=1"
    assert torch.__version__.startswith(target["torch"]), (
        f"Expected torch {target['torch']}, got {torch.__version__}"
    )
    assert torch_npu.__version__.startswith(target["torch"]), (
        f"Expected torch_npu {target['torch_npu']}, got {torch_npu.__version__}"
    )
    assert tilelang.__version__ == target["tilelang"], (
        f"Expected tilelang {target['tilelang']}, got {tilelang.__version__}"
    )
    print(
        f"[deps OK] torch={torch.__version__}, torch_npu={torch_npu.__version__}, "
        f"tilelang={tilelang.__version__}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--dry-run", action="store_true", help="Print the pip command without running it")
    parser.add_argument("--verify-only", action="store_true", help="Only check the installed versions")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest.resolve())
    command = pip_command(requirements(manifest))

    if args.dry_run:
        print(" ".join(command))
        return 0
    if not args.verify_only:
        subprocess.run(command, check=True)

    verify(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
