#!/usr/bin/env python3
"""Build an ABI-compatible deep_ep_ascend wheel with upstream commit hash version."""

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


SOURCE_PATCHES = (
    "deepep_offline_target.patch",
    "deepep_compiler_hash.patch",
    "deepep_cpu_offload.patch",
    "deepep_direct_clos_eid.patch",
)


def build(src_dir: Path, patches_dir: Path, out_dir: Path, plat: str, patch_rev: str = "") -> Path:
    import torch
    import torch_npu

    manifest = load_manifest()
    spec = manifest["packages"]["deep-ep-ascend"]
    release_tag = manifest["release_tag"]

    cann = cann_home()
    env = base_abi_env(cann, require_format=True)
    libstdcxx_a = static_libstdcxx_path(env["CXX"])
    for key in [k for k in env if k.startswith("EP_JIT_")]:
        del env[key]

    graph_header = Path(torch_npu.__file__).resolve().parent / "include/torch_npu/csrc/core/npu/NPUGraphsUtils.h"
    patches_applied: list[str] = []
    if graph_header.is_file() and "isStreamCapturingMayInitCtx" not in graph_header.read_text(encoding="utf-8"):
        compat = (patches_dir / "torch_npu_capture_compat.h").resolve()
        env["CPPFLAGS"] = f'{env.get("CPPFLAGS", "")} -include "{compat}"'.strip()
        patches_applied.append("torch_npu_capture_compat.h")

    commit = subprocess.check_output(["git", "-C", str(src_dir), "rev-parse", "HEAD"], text=True).strip()
    version = package_version(manifest, spec["base_version"], commit, patch_rev, spec=spec)

    with tempfile.TemporaryDirectory(prefix="build-deepep-") as tmp:
        work = Path(tmp)
        checkout = work / "src"
        shutil.copytree(src_dir, checkout, ignore=shutil.ignore_patterns(".git", "build", "*.egg-info"))

        for patch_name in SOURCE_PATCHES:
            patch = (patches_dir / patch_name).resolve()
            run(["git", "apply", str(patch)], cwd=checkout)
            patches_applied.append(patch_name)

        init_py = checkout / "deep_ep" / "__init__.py"
        text = init_py.read_text(encoding="utf-8")
        if "import torch_npu" not in text:
            init_py.write_text("import torch\nimport torch_npu  # noqa: F401\n\n" + text, encoding="utf-8")

        setup_py = checkout / "setup.py"
        stext = setup_py.read_text(encoding="utf-8")
        stext = replace_exact(stext, "name='deep_ep'", "name='deep-ep-ascend'", context="deep_ep name")
        stext = replace_exact(stext, "version=get_package_version(),", f"version={version!r},", context="deep_ep version")
        stext = replace_exact(
            stext,
            "f'-Wl,-rpath,{ascend_home}/lib64',",
            "'-static-libstdc++', '-static-libgcc', '-Wl,--exclude-libs,libstdc++.a', '-Wl,--exclude-libs,libgcc.a',",
            context="deep_ep rpath->static",
        )
        stext = replace_exact(
            stext,
            "libraries = ['ascendcl', 'hcomm', 'torch_npu', 'topoaddrinfo']",
            "libraries = ['ascendcl', 'hcomm', 'torch_npu', 'topoaddrinfo', 'c10', 'torch', 'torch_cpu', 'torch_python']",
            context="deep_ep libraries",
        )
        cxx11_flag = f"'-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}',"
        stext = replace_exact(
            stext,
            "'-O3', '-g1', '-fPIC', '-std=c++20',",
            f"'-O3', '-g1', '-fPIC', '-std=c++20', {cxx11_flag}",
            context="deep_ep cxx_flags",
        )
        stext = replace_exact(
            stext,
            "extra_link_args=extra_link_args,",
            f"extra_objects=[{libstdcxx_a!r}],\n        extra_link_args=extra_link_args,",
            context="deep_ep extra_objects",
        )
        setup_py.write_text(stext, encoding="utf-8")

        (checkout / "deep_ep" / "_build_info.py").write_text(
            build_info_text(
                name="deep-ep-ascend",
                version=version,
                release_tag=release_tag,
                upstream_repo=spec["repo"],
                upstream_commit=commit,
                patches=patches_applied,
            ),
            encoding="utf-8",
        )

        raw_dir = work / "raw_wheels"
        run(
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", str(raw_dir), "."],
            cwd=checkout,
            env=env,
        )
        raw_whl = next(raw_dir.glob("deep_ep_ascend-*.whl"))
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
