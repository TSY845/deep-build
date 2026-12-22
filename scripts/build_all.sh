#!/usr/bin/env bash
# Pure-CPU end-to-end build for Ascend 950 (A5) DeepSeek-V4.1-Flash wheels + JIT cache bundle.
#
# PACKAGES selects which artifacts to build (comma separated, empty = all six):
#   deep-gemm-ascend,deep-ep-ascend,deep-select-ascend,flash-mla-ascend,tile-kernels,deep-jit-cache-a5
#
# deep-jit-cache-a5 needs all five wheels, either built in this run or already
# present in $OUT_DIR/wheels from an earlier run.
set -eo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC_DIR=${SRC_DIR:-"$REPO_ROOT/src"}
OUT_DIR=${OUT_DIR:-"$REPO_ROOT/dist"}
PLAT=${PLAT:-manylinux_2_35_aarch64}
CORE_CONFIGS=${CORE_CONFIGS:-"32:64,36:72"}
PATCH_REV=${PATCH_REV:-}
WORKERS=${WORKERS:-$(nproc)}
(( WORKERS > 16 )) && WORKERS=16

ALL_PACKAGES="deep-gemm-ascend,deep-ep-ascend,deep-select-ascend,flash-mla-ascend,tile-kernels,deep-jit-cache-a5"
WHEEL_PACKAGES="deep-gemm-ascend,deep-ep-ascend,deep-select-ascend,flash-mla-ascend,tile-kernels"
PACKAGES=${PACKAGES:-$ALL_PACKAGES}
PACKAGES=${PACKAGES// /}
# Guard against an all-spaces value collapsing to empty after whitespace stripping.
PACKAGES=${PACKAGES:-$ALL_PACKAGES}

wants() {
  case ",$PACKAGES," in
    *",$1,"*) return 0 ;;
    *) return 1 ;;
  esac
}

# Wheel filename prefix for a package ("deep-gemm-ascend" -> "deep_gemm_ascend").
dist_prefix() { echo "${1//-/_}"; }

for pkg in ${PACKAGES//,/ }; do
  case ",$ALL_PACKAGES," in
    *",$pkg,"*) ;;
    *) echo "Unknown package '$pkg'; valid: $ALL_PACKAGES" >&2; exit 2 ;;
  esac
done

source /usr/local/Ascend/ascend-toolkit/set_env.sh
if [ -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then
  source /usr/local/Ascend/nnal/atb/set_env.sh
fi
set -u

export TORCH_DEVICE_BACKEND_AUTOLOAD=0
mkdir -p "$OUT_DIR"
OUT_DIR=$(cd "$OUT_DIR" && pwd)
mkdir -p "$OUT_DIR/wheels" "$OUT_DIR/cache" "$OUT_DIR/work" "$OUT_DIR/release"

echo "=== PACKAGES: $PACKAGES ==="

echo "=== [0/6] Preflight toolchain & ABI environment ==="
REPO_ROOT="$REPO_ROOT" python3 - <<'PY'
import json, os, platform, sys
from pathlib import Path
import torch, torch_npu, tilelang

manifest = json.loads((Path(os.environ["REPO_ROOT"]) / "manifest.json").read_text(encoding="utf-8"))
tgt = manifest["target"]

assert platform.machine() == "aarch64", f"Expected aarch64, got {platform.machine()}"
py_ver = f"{sys.version_info[0]}.{sys.version_info[1]}"
assert py_ver == tgt["python"], f"Expected Python {tgt['python']}, got {py_ver}"
assert torch.compiled_with_cxx11_abi(), "Expected PyTorch compiled with CXX11_ABI=1"
assert torch.__version__.startswith(tgt["torch"]), f"Expected torch {tgt['torch']}, got {torch.__version__}"
assert torch_npu.__version__.startswith(tgt["torch"]), f"Expected torch_npu {tgt['torch']}, got {torch_npu.__version__}"
from importlib import metadata as importlib_metadata
try:
    npu_dist_version = importlib_metadata.version("torch-npu")
except importlib_metadata.PackageNotFoundError:
    npu_dist_version = torch_npu.__version__
expected_npu = tgt.get("torch_npu", tgt["torch"])
assert npu_dist_version == expected_npu, f"Expected torch-npu {expected_npu}, got {npu_dist_version}"
assert tilelang.__version__ == tgt["tilelang"], f"Expected tilelang {tgt['tilelang']}, got {tilelang.__version__}"

cann_info = Path("/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info")
assert cann_info.is_file(), f"Missing CANN install info: {cann_info}"
cann_ver = ""
for line in cann_info.read_text(encoding="utf-8").splitlines():
    if line.startswith("version="):
        cann_ver = line.split("=", 1)[1].strip()
        break
expected_cann = os.environ.get("DEEP_CANN_VERSION") or tgt["cann"]
if "DEEP_CANN_BUILD" in os.environ:
    expected_build = os.environ["DEEP_CANN_BUILD"]
else:
    expected_build = tgt.get("cann_build") or ""
sys.path.insert(0, str(Path(os.environ["REPO_ROOT"]) / "build"))
from common import cann_home, cann_version_core, select_cxx20_compiler

# The image tag only pins X.Y.Z; the installed toolkit also carries a patch
# suffix (e.g. 9.3.0.P253), so compare the numeric core rather than the string.
expected_core = cann_version_core(expected_cann)
actual_core = cann_version_core(cann_ver)
assert actual_core == expected_core, (
    f"CANN core mismatch: image tag expects {expected_cann!r} "
    f"(core {expected_core}), container reports {cann_ver!r} (core {actual_core})"
)

# DeepGEMM/DeepEP need C++20 <format>, which libstdc++ only ships from GCC 13.
# Fail here instead of ten minutes into the build with "fatal error: format".
try:
    cxx, _ = select_cxx20_compiler(cann_home(), require_format=True)
except RuntimeError as exc:
    raise SystemExit(f"[PREFLIGHT ERROR] {exc}")
print(f"[PREFLIGHT] C++ compiler: {cxx}")
if (expected_cann, expected_build) != (tgt["cann"], tgt.get("cann_build") or ""):
    print(
        f"[PREFLIGHT] CANN baseline from environment: {expected_cann} "
        f"build={expected_build or '(none)'}"
    )
print(
    f"[PREFLIGHT OK] Python {sys.version.split()[0]}, CANN={cann_ver}, "
    f"torch={torch.__version__}, torch_npu={torch_npu.__version__}, tilelang={tilelang.__version__}"
)
PY

# DeepGEMM-Ascend compiles DeepJIT, whose exception.hpp includes
# <elfutils/libdwfl.h>. Fail here instead of ten minutes into the build.
if wants deep-gemm-ascend && [ ! -f /usr/include/elfutils/libdwfl.h ]; then
  echo "[PREFLIGHT ERROR] /usr/include/elfutils/libdwfl.h is missing;" \
       "run scripts/install_system_deps.sh (elfutils-devel on RPM, libdw-dev on apt) in the container" >&2
  exit 1
fi

echo "=== [1/6] Fetch pinned upstream sources ==="
FETCH_ARGS=(--src-dir "$SRC_DIR" --packages "$PACKAGES")
if [ "${SKIP_FETCH:-0}" = "1" ]; then
  python3 "$REPO_ROOT/build/fetch_sources.py" "${FETCH_ARGS[@]}" --verify-only
else
  python3 "$REPO_ROOT/build/fetch_sources.py" "${FETCH_ARGS[@]}"
fi

PATCH_ARG=()
if [ -n "$PATCH_REV" ]; then
  PATCH_ARG=(--patch-rev "$PATCH_REV")
fi

echo "=== [2/6] Build selected ABI-compatible wheels on CPU ==="
# Drop only the wheels being rebuilt so a partial run never wipes its dependencies.
for pkg in ${WHEEL_PACKAGES//,/ }; do
  if wants "$pkg"; then
    rm -f "$OUT_DIR/wheels/$(dist_prefix "$pkg")-"*.whl
  fi
done
if wants deep-gemm-ascend; then
  python3 "$REPO_ROOT/build/build_deep_gemm.py" \
    --src "$SRC_DIR/DeepGEMM-Ascend" --patches "$REPO_ROOT/patches" --out "$OUT_DIR/wheels" --plat "$PLAT" "${PATCH_ARG[@]}"
fi
if wants deep-ep-ascend; then
  python3 "$REPO_ROOT/build/build_deep_ep.py" \
    --src "$SRC_DIR/DeepEP-Ascend" --patches "$REPO_ROOT/patches" --out "$OUT_DIR/wheels" --plat "$PLAT" "${PATCH_ARG[@]}"
fi
if wants deep-select-ascend; then
  python3 "$REPO_ROOT/build/build_deep_select.py" \
    --src "$SRC_DIR/DeepSelect" --patches "$REPO_ROOT/patches" --out "$OUT_DIR/wheels" --plat "$PLAT" "${PATCH_ARG[@]}"
fi
if wants flash-mla-ascend; then
  python3 "$REPO_ROOT/build/build_flash_mla.py" \
    --flashmla-src "$SRC_DIR/FlashMLA" --deepinfer-src "$SRC_DIR/DeepInfer" --patches "$REPO_ROOT/patches" --out "$OUT_DIR/wheels" --plat "$PLAT" "${PATCH_ARG[@]}"
fi
if wants tile-kernels; then
  python3 "$REPO_ROOT/build/build_tile_kernels.py" \
    --src "$SRC_DIR/TileKernels" --out "$OUT_DIR/wheels" "${PATCH_ARG[@]}"
fi

echo "=== [3/6] Verify strict ABI gate & clean CPU import ==="
shopt -s nullglob
BUILT_WHEELS=("$OUT_DIR/wheels/"*.whl)
shopt -u nullglob
if (( ${#BUILT_WHEELS[@]} )); then
  python3 "$REPO_ROOT/tests/test_wheel_abi.py" --max-glibc 2.35 "${BUILT_WHEELS[@]}"
else
  echo "[skip] no wheels present to verify" >&2
fi

HAVE_ALL_WHEELS=1
for pkg in ${WHEEL_PACKAGES//,/ }; do
  shopt -s nullglob
  matches=("$OUT_DIR/wheels/$(dist_prefix "$pkg")-"*.whl)
  shopt -u nullglob
  if (( ${#matches[@]} == 0 )); then
    HAVE_ALL_WHEELS=0
  fi
done

if (( ${#BUILT_WHEELS[@]} )); then
  python3 -m pip install -q --no-deps --force-reinstall "${BUILT_WHEELS[@]}"
  python3 "$REPO_ROOT/tests/test_clean_import.py" --packages "$PACKAGES"
else
  echo "[skip] no wheels present for clean-import gate"
fi

if wants deep-jit-cache-a5; then
  if (( ! HAVE_ALL_WHEELS )); then
    echo "deep-jit-cache-a5 needs all five wheels in $OUT_DIR/wheels; build them or drop it from PACKAGES." >&2
    exit 1
  fi

  echo "=== [4/6] Precompile DG_JIT, TILELANG, and EP_JIT caches on pure CPU ==="
  rm -rf "$OUT_DIR/work/dg_jit" "$OUT_DIR/work/tilelang" "$OUT_DIR/work/ep_jit"
  python3 "$REPO_ROOT/build/precompile_deepep.py" \
    --cache-dir "$OUT_DIR/work/ep_jit" --core-configs "$CORE_CONFIGS" --workers "$WORKERS"
  python3 "$REPO_ROOT/build/precompile_tilelang.py" \
    --cache-dir "$OUT_DIR/work/tilelang" --deepinfer-src "$SRC_DIR/DeepInfer" --core-configs "$CORE_CONFIGS" --workers "$WORKERS"
  python3 "$REPO_ROOT/build/precompile_deepgemm.py" \
    --cache-dir "$OUT_DIR/work/dg_jit" --core-configs "$CORE_CONFIGS" --workers "$WORKERS"

  # The JIT cache ships as the deep_jit_cache_a5 wheel; no separate .tar.gz is
  # produced anymore (see upstream commit "drop redundant cache .tar.gz").
  echo "=== [5/6] Pack unified JIT cache wheel and verify integrity ==="
  rm -f "$OUT_DIR/wheels/"deep_jit_cache_a5-*.whl
  python3 "$REPO_ROOT/build/pack_cache.py" \
    --dg-dir "$OUT_DIR/work/dg_jit" \
    --tl-dir "$OUT_DIR/work/tilelang" \
    --ep-dir "$OUT_DIR/work/ep_jit" \
    --wheel-out "$OUT_DIR/wheels" \
    "${PATCH_ARG[@]}"
  CACHE_WHEEL=$(ls "$OUT_DIR/wheels/"deep_jit_cache_a5-*.whl)
  python3 "$REPO_ROOT/tests/test_wheel_abi.py" --max-glibc 2.35 "$CACHE_WHEEL"
  python3 "$REPO_ROOT/tests/test_cache_integrity.py" "$CACHE_WHEEL"
else
  echo "=== [4/6] [5/6] Skipped: deep-jit-cache-a5 not selected ==="
fi

echo "=== [6/6] Stage flat PyPI wheel release directory & verify SHA256SUMS ==="
rm -rf "$OUT_DIR/release"
mkdir -p "$OUT_DIR/release"
shopt -s nullglob
wheels=("$OUT_DIR/wheels/"*.whl)
shopt -u nullglob
if (( ${#wheels[@]} == 0 )); then
  echo "Nothing to stage: no wheels in $OUT_DIR/wheels" >&2
  exit 1
fi
cp -f "${wheels[@]}" "$OUT_DIR/release/"
(
  cd "$OUT_DIR/release"
  sha256sum *.whl > SHA256SUMS
  sha256sum -c SHA256SUMS
)
ls -lh "$OUT_DIR/release/"
echo "BUILD_ALL_DONE"
