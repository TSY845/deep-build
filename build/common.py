#!/usr/bin/env python3
"""Shared ABI-safe build helpers for Ascend 950 (A5) deep-series wheels."""

import json
import os
import platform
import re
import shutil
import subprocess
import sysconfig
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "manifest.json"

# Host runtime libraries provided by PyTorch / torch_npu / CANN that must NEVER
# be vendored into wheels.
AUDITWHEEL_EXCLUDES = (
    "libtorch.so",
    "libtorch_cpu.so",
    "libtorch_python.so",
    "libtorch_npu.so",
    "libc10.so",
    "libshm.so",
    "libascendcl.so",
    "libnnopbase.so",
    "libopapi.so",
    "libhccl.so",
    "libhccl_fwk.so",
    "libhcomm.so",
    "libtopoaddrinfo.so",
    "libascend_hal.so",
    "libruntime.so",
    "libge_common.so",
    "libmsprofiler.so",
    "libprofapi.so",
    "libacl_op_compiler.so",
    "libaclnn_*.so",
    "liberror_manager.so",
    "libunified_dlog.so",
    "libmmpa.so",
    "libascend_dump.so",
    "libc_sec.so",
    "libascend_protobuf.so*",
)


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def cann_baseline(manifest: dict) -> tuple[str, str]:
    """Return ``(version, build)`` for the effective CANN baseline.

    CI passes ``DEEP_CANN_VERSION`` / ``DEEP_CANN_BUILD`` parsed from the image
    tag; the checked-in manifest is only the fallback for local builds. An
    explicitly empty ``DEEP_CANN_BUILD`` means "formal release without a build
    timestamp", so presence (not truthiness) decides whether it overrides.
    """
    target = manifest["target"]
    version = os.environ.get("DEEP_CANN_VERSION") or target["cann"]
    if "DEEP_CANN_BUILD" in os.environ:
        build = os.environ["DEEP_CANN_BUILD"]
    else:
        build = target.get("cann_build") or ""
    return version, build


def normalize_cann_component(value: str) -> str:
    """Normalize an image-tag version segment to its PEP 440 local form."""
    return value.replace("-", ".").replace("_", ".").lower()


def cann_version_core(value: str) -> tuple[int, int, int]:
    """Return the ``(major, minor, patch)`` core of a CANN version string.

    The image tag carries only ``9.3.0`` while the installed toolkit may report
    a patch suffix such as ``9.3.0.P253``; prerelease tags look like
    ``9.3.0-beta.2``. Only the numeric core is comparable across both, so the
    preflight check compares these tuples instead of the raw strings.
    """
    match = re.match(r"^\s*(\d+)\.(\d+)\.(\d+)", value)
    if not match:
        raise ValueError(f"cannot parse CANN version {value!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def cann_suffix(manifest: dict) -> str:
    """Return the PEP 440 local suffix identifying the CANN baseline, e.g. `cann9.3.0.20261203200000`."""
    version, build = cann_baseline(manifest)
    suffix = f"cann{normalize_cann_component(version)}"
    return f"{suffix}.{build}" if build else suffix


def cann_image() -> str:
    """Return the CANN image reference recorded by CI, if any."""
    return os.environ.get("DEEP_CANN_IMAGE", "")


def tilelang_tag(manifest: dict) -> str:
    """Return the tilelang cache tag, e.g. 0.1.15 -> `tl0115`."""
    return "tl" + "".join(manifest["target"]["tilelang"].split("."))


def format_version(base_version: str, commit: str, patch_rev: str = "", suffix: str = "") -> str:
    """Return PEP 440 version `<semver>+g<7-char-sha>[.patch][.suffix]` (avoids numeric leading-zero stripping)."""
    local = f"g{commit[:7]}"
    if patch_rev:
        local = f"{local}.{patch_rev}"
    if suffix:
        local = f"{local}.{suffix}"
    return f"{base_version}+{local}"


def effective_patch_rev(manifest: dict, spec: dict | None = None, patch_rev: str = "") -> str:
    """Resolve patch revision: explicit CLI/env arg > package/cache spec > top-level manifest."""
    if patch_rev:
        return patch_rev
    if spec and spec.get("patch_rev"):
        return str(spec["patch_rev"])
    return str(manifest.get("patch_rev") or "")


def package_version(
    manifest: dict,
    base_version: str,
    commit: str,
    patch_rev: str = "",
    *,
    spec: dict | None = None,
) -> str:
    """Operator wheel version: `<base>+g<sha>[.patch].cann<ver>.<build>`."""
    rev = effective_patch_rev(manifest, spec, patch_rev)
    return format_version(base_version, commit, rev, suffix=cann_suffix(manifest))


def cache_version(manifest: dict, patch_rev: str = "", *, suffix: str | None = None) -> str:
    """JIT cache wheel version: `<base>+[patch.]cann<ver>.<build>.tl<tilelang>`."""
    cache_spec = manifest["cache_package"]
    base = cache_spec["base_version"]
    rev = effective_patch_rev(manifest, cache_spec, patch_rev)
    cann_seg = cann_suffix(manifest) if suffix is None else suffix
    local = f"{rev}.{cann_seg}" if rev else cann_seg
    return f"{base}+{local}.{tilelang_tag(manifest)}"


def cann_home() -> Path:
    for var in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        val = os.environ.get(var)
        if val and Path(val).is_dir():
            return Path(val).resolve()
    for candidate in ("/usr/local/Ascend/ascend-toolkit/latest", "/usr/local/Ascend/cann"):
        if Path(candidate).is_dir():
            return Path(candidate).resolve()
    raise RuntimeError("CANN toolkit not found; source set_env.sh first.")


CXX_PATH_CANDIDATES = (
    Path("/opt/openEuler/gcc-toolset-14/root/usr/bin/g++"),
    Path("/opt/rh/gcc-toolset-14/root/usr/bin/g++"),
    Path("/opt/rh/gcc-toolset-13/root/usr/bin/g++"),
    Path("/usr/bin/g++-12"),
    Path("/usr/bin/g++-13"),
    Path("/usr/bin/g++-14"),
)
CXX_NAME_CANDIDATES = ("g++-14", "g++-13", "g++-12")


def compiler_supports_format(cxx: str) -> bool:
    """Return True if *cxx* can find the C++20 ``<format>`` header.

    libstdc++ only ships ``<format>`` from GCC 13 onwards, so GCC 12 (the
    jammy toolchain) cannot compile DeepJIT/DeepEP even with ``-std=c++20``.
    """
    try:
        proc = subprocess.run(
            [cxx, "-std=c++20", "-x", "c++", "-E", "-"],
            input="#include <format>\n",
            text=True,
            capture_output=True,
            check=False,
        )
    except OSError:
        return False
    return proc.returncode == 0


def select_cxx20_compiler(cann: Path, *, require_format: bool = False) -> tuple[str, bool]:
    """Return (cxx_path, is_hcc_cross_toolchain).

    ``require_format`` filters out compilers whose standard library lacks the
    C++20 ``<format>`` header. DeepGEMM and DeepEP need it; FlashMLA does not,
    so it keeps the historical GCC 12 preference.
    """
    sdk_cxx = cann / "tools/hcc/bin/aarch64-target-linux-gnu-g++"
    if env_cxx := os.environ.get("CXX"):
        is_hcc = sdk_cxx.is_file() and Path(env_cxx).resolve() == sdk_cxx.resolve()
        if require_format and not compiler_supports_format(env_cxx):
            raise RuntimeError(
                f"CXX={env_cxx} does not provide the C++20 <format> header; "
                "install g++-13 and point CXX at it (or unset CXX)"
            )
        return env_cxx, is_hcc

    candidates: list[Path] = [path for path in CXX_PATH_CANDIDATES if path.is_file()]
    for name in CXX_NAME_CANDIDATES:
        if found := shutil.which(name):
            path = Path(found)
            if path not in candidates:
                candidates.append(path)

    for candidate in candidates:
        if not require_format or compiler_supports_format(str(candidate)):
            return str(candidate), False

    if platform.machine() == "aarch64" and sdk_cxx.is_file():
        if not require_format or compiler_supports_format(str(sdk_cxx)):
            return str(sdk_cxx), True

    if require_format:
        raise RuntimeError(
            "no C++ compiler with the C++20 <format> header found; "
            "run scripts/install_system_deps.sh (installs g++-13)"
        )

    return shutil.which("g++") or "g++", False


def base_abi_env(cann: Path, *, require_format: bool = False) -> dict[str, str]:
    """Build environment with private static libstdc++ and clean C++20 settings."""
    env = os.environ.copy()
    cxx, is_hcc = select_cxx20_compiler(cann, require_format=require_format)
    env["CXX"] = cxx
    if is_hcc:
        cc = str(Path(cxx).with_name("aarch64-target-linux-gnu-gcc"))
        if Path(cc).is_file():
            env["CC"] = cc
        multiarch = sysconfig.get_config_var("MULTIARCH") or ""
        host_lib = Path("/usr/lib") / multiarch
        if not (host_lib / "libdw.so").is_file() and not (host_lib / "libdw.so.1").is_file():
            host_lib = Path("/usr/lib64")
        env["CPPFLAGS"] = f'{env.get("CPPFLAGS", "")} -idirafter /usr/include'.strip()
        env["CFLAGS"] = f'{env.get("CFLAGS", "")} -idirafter /usr/include'.strip()
        hcc_lib = cann / "tools/hcc/aarch64-target-linux-gnu/lib64"
        env["LD_LIBRARY_PATH"] = f"{hcc_lib}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        extra_ld = f"-L{host_lib}"
    else:
        extra_ld = ""
        # Keep the C compiler from the same toolchain when a versioned g++ is
        # selected (e.g. g++-12 on Ubuntu 22.04), so C/C++ objects are built by
        # one GCC release.
        cc = shutil.which(Path(cxx).name.replace("g++", "gcc"))
        if cc:
            env.setdefault("CC", cc)

    static_flags = "-static-libstdc++ -static-libgcc -Wl,--exclude-libs,libstdc++.a -Wl,--exclude-libs,libgcc.a"
    env["LDFLAGS"] = f'{env.get("LDFLAGS", "")} {extra_ld} {static_flags}'.strip()
    env.setdefault("MAX_JOBS", str(min(os.cpu_count() or 4, 16)))
    return env


def static_libstdcxx_path(cxx: str) -> str:
    """Resolve the compiler's static ``libstdc++.a`` archive path.

    PyTorch's ``libtorch_cpu.so`` and ``libc10.so`` export unversioned ``std::``
    symbols (such as ``std::filesystem::status`` and
    ``std::ios_base_library_init``). Because setuptools places ``-ltorch_cpu``
    ahead of the compiler's implicit trailing ``-static-libstdc++``, GNU ld
    would bind ``std::filesystem::*`` dynamically to ``libtorch_cpu.so`` (which
    uses system ``libstdc++.so.6``'s ``generic_category`` singleton) while
    pulling ``std::_V2::generic_category()`` privately from ``libstdc++.a``,
    breaking ``error_code == std::errc::*`` comparisons at runtime.

    Passing this archive via ``extra_objects`` places it before ``-ltorch_cpu``
    so every ``libstdc++`` symbol is resolved from one private static copy
    hidden by ``-Wl,--exclude-libs,libstdc++.a``.
    """
    out = subprocess.check_output([cxx, "-print-file-name=libstdc++.a"], text=True).strip()
    path = Path(out)
    if not path.is_file():
        raise RuntimeError(f"Could not locate static libstdc++.a for {cxx!r} (got {out!r})")
    return str(path.resolve())


def replace_exact(text: str, old: str, new: str, *, context: str = "") -> str:
    """Replace `old` with `new`, requiring exactly one occurrence so anchor drift fails fast."""
    count = text.count(old)
    if count != 1:
        label = f" ({context})" if context else ""
        raise RuntimeError(f"Expected exactly 1 occurrence of anchor{label}, found {count}: {old!r}")
    return text.replace(old, new, 1)


def run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def detect_default_plat() -> str:
    """Detect manylinux platform matching the build container's glibc version."""
    out = subprocess.check_output(["ldd", "--version"], text=True).splitlines()[0]
    m = re.search(r"(\d+)\.(\d+)\s*$", out)
    if m:
        return f"manylinux_{m.group(1)}_{m.group(2)}_aarch64"
    return "manylinux_2_35_aarch64"


def strip_absolute_rpaths(wheel_path: Path) -> Path:
    """Remove build-machine absolute RPATH/RUNPATH entries while preserving $ORIGIN entries."""
    patchelf = shutil.which("patchelf")
    if not patchelf:
        return wheel_path

    norpath_dir = wheel_path.parent / "norpath"
    norpath_dir.mkdir(exist_ok=True)
    stripped = norpath_dir / wheel_path.name
    with tempfile.TemporaryDirectory(prefix="strip-rpath-") as tmp:
        tmp_dir = Path(tmp)
        with ZipFile(wheel_path, "r") as zin, ZipFile(stripped, "w", compression=ZIP_DEFLATED) as zout:
            for info in zin.infolist():
                data = zin.read(info.filename)
                if info.filename.endswith(".so") or ".so." in Path(info.filename).name:
                    so_tmp = tmp_dir / Path(info.filename).name
                    so_tmp.write_bytes(data)
                    cur = subprocess.check_output([patchelf, "--print-rpath", str(so_tmp)], text=True).strip()
                    rel_entries = [e for e in cur.split(":") if e.startswith("$ORIGIN")]
                    if rel_entries:
                        run([patchelf, "--set-rpath", ":".join(rel_entries), str(so_tmp)])
                    elif cur:
                        run([patchelf, "--remove-rpath", str(so_tmp)])
                    data = so_tmp.read_bytes()
                zout.writestr(info, data)
    return stripped


def repair_wheel(wheel_path: Path, out_dir: Path, *, plat: str = "auto") -> Path:
    """Repair a native wheel with auditwheel (vendoring libdw/libelf, excluding torch/CANN)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if plat == "auto":
        plat = detect_default_plat()
    if shutil.which("auditwheel") is None:
        raise RuntimeError("auditwheel is required to produce ABI-verified manylinux wheels")

    wheel_path = strip_absolute_rpaths(wheel_path)

    import torch
    import torch_npu

    cann = cann_home()
    extra_ld = [
        str(Path(torch.__file__).resolve().parent / "lib"),
        str(Path(torch_npu.__file__).resolve().parent / "lib"),
        str(cann / "lib64"),
        str(cann / "aarch64-linux" / "lib64"),
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join([*extra_ld, env.get("LD_LIBRARY_PATH", "")]).rstrip(":")

    cmd = ["auditwheel", "repair", "--plat", plat, "-w", str(out_dir)]
    for lib in AUDITWHEEL_EXCLUDES:
        cmd.extend(["--exclude", lib])
    cmd.append(str(wheel_path))
    run(cmd, env=env)

    repaired = sorted(out_dir.glob(f"{wheel_path.name.split('-')[0]}-*.whl"), key=lambda p: p.stat().st_mtime)
    if not repaired:
        raise RuntimeError(f"auditwheel produced no output wheel for {wheel_path}")
    return repaired[-1]


def build_info_text(
    *,
    name: str,
    version: str,
    release_tag: str,
    upstream_repo: str,
    upstream_commit: str,
    patches: list[str],
) -> str:
    import torch
    import torch_npu

    cann = cann_home()
    bisheng_ver = subprocess.check_output(["bisheng", "--version"], text=True).strip().splitlines()[0]
    cann_version, cann_build = cann_baseline(load_manifest())
    return (
        '"""Build metadata for ABI and provenance diagnostics."""\n\n'
        f"PACKAGE = {name!r}\n"
        f"VERSION = {version!r}\n"
        f"RELEASE_TAG = {release_tag!r}\n"
        f"UPSTREAM_REPO = {upstream_repo!r}\n"
        f"UPSTREAM_COMMIT = {upstream_commit!r}\n"
        f"PATCHES = {patches!r}\n"
        f"TORCH_VERSION = {torch.__version__!r}\n"
        f"TORCH_CXX11_ABI = {bool(torch.compiled_with_cxx11_abi())!r}\n"
        f"TORCH_NPU_VERSION = {torch_npu.__version__!r}\n"
        f"CANN_VERSION = {cann_version!r}\n"
        f"CANN_BUILD = {cann_build!r}\n"
        f"CANN_IMAGE = {cann_image()!r}\n"
        f"CANN_HOME = {str(cann)!r}\n"
        f"BISHENG_VERSION = {bisheng_ver!r}\n"
    )
