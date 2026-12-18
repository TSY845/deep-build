#!/usr/bin/env python3
"""Build an ABI-compatible deep_select_ascend wheel with upstream commit hash version."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from common import (
    base_abi_env,
    build_info_text,
    cann_home,
    package_version,
    load_manifest,
    repair_wheel,
    replace_exact,
    run,
    static_libstdcxx_path,
)


def build(src_dir: Path, patches_dir: Path, out_dir: Path, plat: str, patch_rev: str = "") -> Path:
    manifest = load_manifest()
    spec = manifest["packages"]["deep-select-ascend"]
    release_tag = manifest["release_tag"]

    cann = cann_home()
    env = base_abi_env(cann)
    bisheng = shutil.which("bisheng") or str(cann / "bin" / "bisheng")
    libstdcxx_a = static_libstdcxx_path(bisheng)
    env["DEEP_SELECT_BUILD_TARGET_PLATFORM"] = "ASCEND"
    env["ASCEND_NPU_ARCH"] = manifest["target"]["npu_arch"]
    env["ASCEND_HOME_PATH"] = str(cann)
    env.pop("CPPFLAGS", None)
    env.pop("CFLAGS", None)

    commit = subprocess.check_output(["git", "-C", str(src_dir), "rev-parse", "HEAD"], text=True).strip()
    version = package_version(manifest, spec["base_version"], commit, patch_rev, spec=spec)

    with tempfile.TemporaryDirectory(prefix="build-deepselect-") as tmp:
        work = Path(tmp)
        checkout = work / "src"
        shutil.copytree(src_dir, checkout, ignore=shutil.ignore_patterns(".git", "build", "*.egg-info"))

        patch = (patches_dir / "deepselect_host_compat.patch").resolve()
        run(["git", "apply", str(patch)], cwd=checkout)

        init_py = checkout / "deep_select" / "__init__.py"
        if init_py.is_file():
            text = init_py.read_text(encoding="utf-8")
            if "import torch_npu" not in text:
                init_py.write_text("import torch\nimport torch_npu  # noqa: F401\n\n" + text, encoding="utf-8")

        # Ascend-only wheel must select NPU backend even in CPU-only containers (no /dev/davinci_manager).
        iface_py = checkout / "deep_select" / "interface.py"
        itext = iface_py.read_text(encoding="utf-8")
        itext = replace_exact(
            itext,
            '_IS_ASCEND = os.path.exists("/dev/davinci_manager")',
            "_IS_ASCEND = True",
            context="deep_select _IS_ASCEND",
        )
        iface_py.write_text(itext, encoding="utf-8")

        # setup.py imports tests.kernelkit only for Platform / get_current_platform /
        # check_kernel_reg_spill_in_artifact. Pure-CPU build containers have neither triton
        # (imported by tests/kernelkit/bench.py) nor lspci (called by platform.py).
        kk_init_py = checkout / "tests" / "kernelkit" / "__init__.py"
        kk_text = kk_init_py.read_text(encoding="utf-8")
        kk_text = replace_exact(kk_text, "from . import bench\n", "", context="deep_select kernelkit bench module")
        kk_text = replace_exact(
            kk_text,
            "from .bench import bench, bench_by_cuda_events\n",
            "",
            context="deep_select kernelkit bench symbols",
        )
        kk_init_py.write_text(kk_text, encoding="utf-8")

        platform_py = checkout / "tests" / "kernelkit" / "platform.py"
        ptext = platform_py.read_text(encoding="utf-8")
        ptext = replace_exact(
            ptext,
            '    if os.path.exists("/dev/davinci_manager"):\n        return Platform.ASCEND',
            '    if os.environ.get("DEEP_SELECT_BUILD_TARGET_PLATFORM") == "ASCEND" or os.path.exists("/dev/davinci_manager"):\n        return Platform.ASCEND',
            context="deep_select kernelkit platform",
        )
        platform_py.write_text(ptext, encoding="utf-8")

        setup_py = checkout / "setup.py"
        stext = setup_py.read_text(encoding="utf-8")
        stext = replace_exact(stext, 'name="deep_select"', 'name="deep-select-ascend"', context="deep_select name")
        stext = replace_exact(
            stext,
            'version=f"{__version__}+{git_rev}.{datetime_rev}"',
            f"version={version!r}",
            context="deep_select version",
        )
        stext = replace_exact(
            stext,
            '            extra_link_args=[\n'
            '                "-Wl,-Bsymbolic-functions",',
            f'            extra_objects=[{libstdcxx_a!r}],\n'
            '            extra_link_args=[\n'
            '                "-Wl,-Bsymbolic-functions",\n'
            '                "-static-libstdc++",\n'
            '                "-static-libgcc",\n'
            '                "-Wl,--exclude-libs,libstdc++.a",\n'
            '                "-Wl,--exclude-libs,libgcc.a",',
            context="deep_select static link args",
        )
        setup_py.write_text(stext, encoding="utf-8")

        (checkout / "deep_select" / "_build_info.py").write_text(
            build_info_text(
                name="deep-select-ascend",
                version=version,
                release_tag=release_tag,
                upstream_repo=spec["repo"],
                upstream_commit=commit,
                patches=spec["patches"],
            ),
            encoding="utf-8",
        )

        raw_dir = work / "raw_wheels"
        run(
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", str(raw_dir), "."],
            cwd=checkout,
            env=env,
        )
        raw_whl = next(raw_dir.glob("deep_select_ascend-*.whl"))
        repaired = repair_wheel(raw_whl, out_dir, plat=plat)
        print(f"Built wheel: {repaired}", flush=True)
        return repaired


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--patches", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plat", default="manylinux_2_35_aarch64")
    p.add_argument("--patch-rev", default="")
    args = p.parse_args()
    build(args.src.resolve(), args.patches.resolve(), args.out.resolve(), args.plat, args.patch_rev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
