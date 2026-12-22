#!/usr/bin/env python3
"""Build a Python-ABI-independent (py3-none-manylinux_2_35_aarch64) flash_mla_ascend wheel.

Bundles:
  - flash_mla_ascend/_flashmla_C.so (STABLE_TORCH_LIBRARY, TORCH_TARGET_VERSION=2.10+, no libpython)
  - flash_mla_ascend/flashmla_kv/ (pinned DeepInfer TileLang KV cache leaves + licenses)
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import (
    build_info_text,
    cann_home,
    package_version,
    load_manifest,
    repair_wheel,
    run,
    select_cxx20_compiler,
)

NPU_ARCH = "dav-3510"
TORCH_TARGET_VERSION = "0x020a000000000000"  # PyTorch Stable ABI >= 2.10
SOURCE_PATCHES = ("flashmla_36core_compat.patch",)
HOST_SOURCES = (
    "csrc/api/api.cpp",
    "csrc/api/sparse_prefill.cpp",
    "csrc/api/sparse_decode.cpp",
    "csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp",
    "csrc/api/ascend_stream.cpp",
)
KERNEL_SOURCES_GLOB = "csrc/ascend_kernels/prefill/sparse/instantiations/*.asc"
DEEPINFER_LEAVES = (
    "common.py",
    "cache_common.py",
    "asc/kv_quant.py",
    "asc/store_kv_cache.py",
    "asc/load_paged_kv_cache.py",
    "asc/rstd_1ulp.py",
    "asc/fused_transform.py",
)

PACKAGE_INIT_TEMPLATE = '''"""Prebuilt FlashMLA Ascend 950 operators + pinned DeepInfer flashmla_kv TileLang leaves."""

from pathlib import Path

import torch

__version__ = {version!r}

LIBRARY_PATH = Path(__file__).resolve().parent / "_flashmla_C.so"
KV_KERNELS_DIR = Path(__file__).resolve().parent / "flashmla_kv"
OPERATOR_NAMES = (
    "sparse_decode_fwd",
    "sparse_prefill_fwd",
    "fused_norm_rope_attn_rope_cast_fwd",
    "fused_norm_rope_attn_rope_cast_decode",
    "permute_q_b_proj",
    "permute_wv_proj",
)
_LOADED = False


def load() -> Path:
    """Load _flashmla_C.so and register torch.ops.flash_mla::*."""
    global _LOADED
    if not _LOADED:
        import torch_npu  # noqa: F401 -- load NPU runtime libraries before the extension

        torch.ops.load_library(str(LIBRARY_PATH))
        missing = [name for name in OPERATOR_NAMES if not hasattr(torch.ops.flash_mla, name)]
        if missing:
            raise RuntimeError(f"{{LIBRARY_PATH}} failed to register flash_mla ops: {{missing}}")
        _LOADED = True
    return LIBRARY_PATH


def get_library_path() -> Path:
    return LIBRARY_PATH


def get_kv_kernels_dir() -> Path:
    return KV_KERNELS_DIR
'''

PACKAGE_SETUP_TEMPLATE = '''from setuptools import setup
from setuptools.dist import Distribution
from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


class BinaryDist(Distribution):
    def has_ext_modules(self):
        return True


class Py3NoneWheel(_bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        _, _, plat = super().get_tag()
        # _flashmla_C.so uses STABLE_TORCH_LIBRARY with zero libpython/pybind11 dependency.
        return "py3", "none", plat


setup(
    name="flash-mla-ascend",
    version={version!r},
    packages=["flash_mla_ascend"],
    package_data={{"flash_mla_ascend": ["_flashmla_C.so", "flashmla_kv/*", "flashmla_kv/asc/*"]}},
    include_package_data=True,
    distclass=BinaryDist,
    cmdclass={{"bdist_wheel": Py3NoneWheel}},
    zip_safe=False,
)
'''


def compile_flashmla_so(flashmla_src: Path, build_dir: Path, cann: Path) -> Path:
    import torch
    import torch_npu
    from torch.utils.cpp_extension import include_paths

    bisheng = shutil.which("bisheng")
    if not bisheng:
        raise RuntimeError("bisheng not found on PATH")
    host_cxx, is_hcc = select_cxx20_compiler(cann)
    torch_home = Path(torch.__file__).resolve().parent
    torch_npu_home = Path(torch_npu.__file__).resolve().parent

    include_dirs = [
        flashmla_src / "csrc",
        flashmla_src / "csrc/3rdparty/kerutils/include",
        *include_paths(),
        torch_npu_home / "include",
        cann / "aarch64-linux/include",
        cann / "aarch64-linux/asc/include",
    ]
    inc_flags = [tok for d in include_dirs for tok in ("-isystem", str(d))]
    common_flags = [
        "-fPIC",
        f"-DTORCH_TARGET_VERSION={TORCH_TARGET_VERSION}",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
        "-Ofast",
        "-std=c++20",
        "-DFLASH_MLA_IS_BUILD_ON_ASCEND",
    ]
    device_flags = [
        f"--npu-arch={NPU_ARCH}",
        "-mllvm",
        "-enable-hiipu-vf-loop-unroll",
        "--cce-res-usage",
        "-Wno-unneeded-internal-declaration",
        "-Wno-microsoft-template",
        "-Wno-deprecated-declarations",
        "-mllvm",
        "-cce-aicore-dcpreload-args=false",
        "--cce-disable-vf-stack-reserved-ubuf",
    ]

    kernel_sources = sorted(flashmla_src.glob(KERNEL_SOURCES_GLOB))
    if not kernel_sources:
        raise RuntimeError(f"No kernel instantiations found under {flashmla_src / KERNEL_SOURCES_GLOB}")
    sources = [*(flashmla_src / p for p in HOST_SOURCES), *kernel_sources]

    obj_dir = build_dir / "obj"
    objects = [obj_dir / src.relative_to(flashmla_src).with_suffix(".o") for src in sources]
    for obj in objects:
        obj.parent.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    host_extra = ["-idirafter", "/usr/include"] if is_hcc else []
    host_cmd = [host_cxx, *common_flags, *host_extra]
    dev_cmd = [bisheng, *common_flags, *device_flags]

    jobs = int(os.environ.get("MAX_JOBS", str(min(os.cpu_count() or 4, 12))))
    print(f"Compiling {len(sources)} FlashMLA TUs with {jobs} jobs (host={host_cxx})", flush=True)

    def _compile_one(src: Path, obj: Path) -> None:
        base = dev_cmd if src.suffix == ".asc" else host_cmd
        subprocess.run([*base, *inc_flags, "-c", str(src), "-o", str(obj)], cwd=build_dir, check=True)

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = {pool.submit(_compile_one, s, o): s for s, o in zip(sources, objects, strict=True)}
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as exc:
                failures.append(f"{futs[fut]}: {exc}")
    if failures:
        raise RuntimeError("FlashMLA compile failures:\n" + "\n".join(failures))

    cann_lib = cann / "aarch64-linux/lib64"
    runtime_a = cann_lib / "libascendc_runtime.a"
    if not runtime_a.is_file():
        raise RuntimeError(f"Missing {runtime_a}")

    out_so = build_dir / "_flashmla_C.so"
    link_cmd = [
        bisheng,
        "-shared",
        *(str(o) for o in objects),
        str(runtime_a),
        f"-L{torch_home / 'lib'}",
        f"-L{torch_npu_home / 'lib'}",
        f"-L{cann_lib}",
        "-ltorch_npu",
        "-lascendcl",
        "-ltorch",
        "-ltorch_cpu",
        "-lc10",
        "-Wl,-Bsymbolic-functions",
        "-o",
        str(out_so),
    ]
    run(link_cmd, cwd=build_dir)
    return out_so


def build(
    flashmla_src: Path,
    deepinfer_src: Path,
    out_dir: Path,
    plat: str,
    patch_rev: str = "",
    patches_dir: Path | None = None,
) -> Path:
    manifest = load_manifest()
    spec = manifest["packages"]["flash-mla-ascend"]
    release_tag = manifest["release_tag"]

    if patches_dir is None:
        patches_dir = Path(__file__).resolve().parent.parent / "patches"

    fmla_rev = subprocess.check_output(["git", "-C", str(flashmla_src), "rev-parse", "HEAD"], text=True).strip()
    di_rev = subprocess.check_output(["git", "-C", str(deepinfer_src), "rev-parse", "HEAD"], text=True).strip()
    version = package_version(manifest, spec["base_version"], fmla_rev, patch_rev, spec=spec)

    cann = cann_home()
    with tempfile.TemporaryDirectory(prefix="build-flashmla-") as tmp:
        work = Path(tmp)
        checkout = work / "src"
        shutil.copytree(flashmla_src, checkout, ignore=shutil.ignore_patterns(".git", "build", "*.egg-info"))
        for patch_name in SOURCE_PATCHES:
            patch = (patches_dir / patch_name).resolve()
            run(["git", "apply", str(patch)], cwd=checkout)

        so_path = compile_flashmla_so(checkout, work / "build", cann)

        pkg_root = work / "pkg"
        pkg = pkg_root / "flash_mla_ascend"
        kv_dst = pkg / "flashmla_kv"
        (kv_dst / "asc").mkdir(parents=True, exist_ok=True)

        shutil.copy2(so_path, pkg / "_flashmla_C.so")
        (pkg / "__init__.py").write_text(PACKAGE_INIT_TEMPLATE.format(version=version), encoding="utf-8")

        tilelang_src = deepinfer_src / "deepinfer/model_executor/layers/tilelang_ops"
        for rel in DEEPINFER_LEAVES:
            shutil.copy2(tilelang_src / rel, kv_dst / rel)
        shutil.copy2(deepinfer_src / "LICENSE", kv_dst / "LICENSE")
        shutil.copy2(flashmla_src / "LICENSE", kv_dst / "FLASHMLA-LICENSE")

        (pkg / "_build_info.py").write_text(
            build_info_text(
                name="flash-mla-ascend",
                version=version,
                release_tag=release_tag,
                upstream_repo=f"{spec['repo']}@{fmla_rev[:7]}+{spec['deepinfer_repo']}@{di_rev[:7]}",
                upstream_commit=fmla_rev,
                patches=spec["patches"],
            ),
            encoding="utf-8",
        )
        (pkg_root / "setup.py").write_text(PACKAGE_SETUP_TEMPLATE.format(version=version), encoding="utf-8")

        raw_dir = work / "raw_wheels"
        run(
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", str(raw_dir), "."],
            cwd=pkg_root,
        )
        raw_whl = next(raw_dir.glob("flash_mla_ascend-*.whl"))
        repaired = repair_wheel(raw_whl, out_dir, plat=plat)
        print(f"Built wheel: {repaired}", flush=True)
        return repaired


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flashmla-src", type=Path, required=True)
    p.add_argument("--deepinfer-src", type=Path, required=True)
    p.add_argument("--patches", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plat", default="manylinux_2_35_aarch64")
    p.add_argument("--patch-rev", default="")
    args = p.parse_args()
    patches_dir = args.patches.resolve() if args.patches is not None else None
    build(
        args.flashmla_src.resolve(),
        args.deepinfer_src.resolve(),
        args.out.resolve(),
        args.plat,
        args.patch_rev,
        patches_dir=patches_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
