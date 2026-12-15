#!/usr/bin/env python3
"""Build an ABI-compatible deep_gemm_ascend wheel with upstream commit hash version."""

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
    spec = manifest["packages"]["deep-gemm-ascend"]
    release_tag = manifest["release_tag"]

    cann = cann_home()
    env = base_abi_env(cann, require_format=True)
    libstdcxx_a = static_libstdcxx_path(env["CXX"])
    for key in [k for k in env if k.startswith("DG_JIT_")]:
        del env[key]
    env.pop("DG_SKIP_BUILD", None)

    syrk_compat = (patches_dir / "gemm_syrk_compat.h").resolve()
    env["CFLAGS"] = f'{env.get("CFLAGS", "")} -include "{syrk_compat}"'.strip()
    env["CPPFLAGS"] = f'{env.get("CPPFLAGS", "")} -include "{syrk_compat}"'.strip()

    commit = subprocess.check_output(["git", "-C", str(src_dir), "rev-parse", "HEAD"], text=True).strip()
    version = package_version(manifest, spec["base_version"], commit, patch_rev, spec=spec)

    with tempfile.TemporaryDirectory(prefix="build-deepgemm-") as tmp:
        work = Path(tmp)
        checkout = work / "src"
        shutil.copytree(src_dir, checkout, ignore=shutil.ignore_patterns(".git", "build", "*.egg-info"))

        for patch_name in (
            "projection_cache.patch",
            "deepgemm_offline_target.patch",
            "deepgemm_36core_compat.patch",
            "deepgemm_compiler_hash.patch",
            "deepgemm_mqa_l2_cache_hint.patch",
            "deepgemm_a4w4_megamoe.patch",
        ):
            patch = (patches_dir / patch_name).resolve()
            run(["git", "apply", str(patch)], cwd=checkout)

        init_py = checkout / "deep_gemm" / "__init__.py"
        text = init_py.read_text(encoding="utf-8")
        if "import torch_npu" not in text:
            text = text.replace("import torch\n", "import torch\nimport torch_npu  # noqa: F401\n", 1)
            init_py.write_text(text, encoding="utf-8")

        setup_py = checkout / "setup.py"
        stext = setup_py.read_text(encoding="utf-8")
        stext = replace_exact(stext, "name='deep_gemm'", "name='deep-gemm-ascend'", context="deep_gemm name")
        stext = replace_exact(stext, "version=get_package_version(),", f"version={version!r},", context="deep_gemm version")
        stext = replace_exact(
            stext,
            "extra_link_args=['-Wl,-Bsymbolic-functions']",
            f"extra_objects=[{libstdcxx_a!r}],\n"
            "                         extra_link_args=['-Wl,-Bsymbolic-functions', '-static-libstdc++', '-static-libgcc', "
            "'-Wl,--exclude-libs,libstdc++.a', '-Wl,--exclude-libs,libgcc.a']",
            context="deep_gemm extra_link_args",
        )
        setup_py.write_text(stext, encoding="utf-8")

        (checkout / "deep_gemm" / "_build_info.py").write_text(
            build_info_text(
                name="deep-gemm-ascend",
                version=version,
                release_tag=release_tag,
                upstream_repo=spec["repo"],
                upstream_commit=commit,
                patches=spec["patches"],
            ),
            encoding="utf-8",
        )

        shutil.copy2(checkout / "LICENSE", checkout / "deep_gemm" / "LICENSE")
        lic_dir = checkout / "deep_gemm" / "licenses"
        lic_dir.mkdir(exist_ok=True)
        for sub in ("deep-jit", "magic_enum"):
            for lf in (checkout / "third-party" / sub).glob("LICENSE*"):
                shutil.copy2(lf, lic_dir / f"{sub}-{lf.name}")

        raw_dir = work / "raw_wheels"
        run(
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", str(raw_dir), "."],
            cwd=checkout,
            env=env,
        )
        raw_whl = next(raw_dir.glob("deep_gemm_ascend-*.whl"))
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
