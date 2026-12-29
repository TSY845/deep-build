#!/usr/bin/env python3
"""L1 fast static tests: manifest schema, patch files, and Python syntax."""

import json
import py_compile
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
EXPECTED_PACKAGES = {
    "deep-gemm-ascend",
    "deep-ep-ascend",
    "deep-select-ascend",
    "flash-mla-ascend",
    "tile-kernels",
}


def test_manifest_schema_and_commits():
    manifest = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["release_tag"].startswith("public-release-")
    patch_rev = manifest.get("patch_rev", "")
    if patch_rev:
        assert re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", patch_rev), (
            f"patch_rev {patch_rev!r} must start with a letter and be alphanumeric for PEP 440 local versions"
        )
    target = manifest["target"]
    assert target["npu_arch"] == "dav-3510"
    assert target["num_aicore_cores"] == 32
    assert target["num_vec_cores"] == 64
    assert target["torch_npu"].startswith(target["torch"]), "torch_npu must track the torch pin"

    model = manifest["model_profile"]
    assert model["prefill_ep_sizes"] == [8]
    assert set(model["decode_ep_sizes"]) >= {8, 16, 32, 64, 128}

    pkgs = manifest["packages"]
    assert set(pkgs.keys()) == EXPECTED_PACKAGES
    for name, spec in pkgs.items():
        assert HEX40_RE.match(spec["commit"]), f"{name}: commit must be a 40-char SHA"
        assert spec["base_version"], f"{name}: missing base_version"
        for patch_name in spec.get("patches", []):
            patch_path = REPO_ROOT / "patches" / patch_name
            assert patch_path.is_file(), f"{name}: missing patch file {patch_path}"
            assert patch_path.stat().st_size > 0, f"{name}: empty patch file {patch_path}"
    fmla = pkgs["flash-mla-ascend"]
    assert HEX40_RE.match(fmla["deepinfer_commit"]), "flash-mla-ascend: deepinfer_commit must be 40-char SHA"


def test_manifest_abi_matches_wheel_gate_and_platform():
    import sys

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_wheel_abi import MAX_GLIBC, MAX_GLIBCXX

    manifest = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))
    target = manifest["target"]
    assert target["max_glibc"] == ".".join(map(str, MAX_GLIBC))
    assert target["max_glibcxx"] == ".".join(map(str, MAX_GLIBCXX))

    expected_plat = f"manylinux_{MAX_GLIBC[0]}_{MAX_GLIBC[1]}_aarch64"
    assert target["manylinux_plat"] == expected_plat

    build_all = (REPO_ROOT / "scripts" / "build_all.sh").read_text(encoding="utf-8")
    assert expected_plat in build_all, "build_all.sh must default to the manifest platform"
    assert f"--max-glibc {target['max_glibc']}" in build_all
    assert expected_plat in (REPO_ROOT / "build" / "common.py").read_text(encoding="utf-8")


def test_all_python_scripts_compile():
    py_files = sorted(list((REPO_ROOT / "build").glob("*.py")) + list((REPO_ROOT / "tests").glob("*.py")))
    assert py_files, "Expected Python scripts under build/ and tests/"
    for path in py_files:
        py_compile.compile(str(path), doraise=True)


def test_version_formatting():
    import sys

    sys.path.insert(0, str(REPO_ROOT / "build"))
    from common import format_version

    sha = "fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7"
    assert format_version("0.1.6", sha) == "0.1.6+gfd5d22d"
    assert format_version("0.1.6", "012345685e17d6b47bab5587a53cde4a7c3c7cf7") == "0.1.6+g0123456"
    assert format_version("0.1.6", sha, "r2") == "0.1.6+gfd5d22d.r2"
    assert (
        format_version("0.1.6", sha, suffix="cann9.3.0.20261203200000")
        == "0.1.6+gfd5d22d.cann9.3.0.20261203200000"
    )
    assert (
        format_version("0.1.6", sha, "r2", suffix="cann9.3.0.20261203200000")
        == "0.1.6+gfd5d22d.r2.cann9.3.0.20261203200000"
    )


def test_manifest_cann_suffix_and_cache_version():
    import sys

    sys.path.insert(0, str(REPO_ROOT / "build"))
    from common import cache_version, cann_suffix, effective_patch_rev, package_version, tilelang_tag

    manifest = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))
    target = manifest["target"]
    patch_rev = manifest.get("patch_rev", "")
    patch_dot = f".{patch_rev}" if patch_rev else ""
    cache_patch_dot = f"{patch_rev}." if patch_rev else ""
    assert re.fullmatch(r"\d{14}", target["cann_build"])
    assert cann_suffix(manifest) == f"cann{target['cann']}.{target['cann_build']}"
    assert cann_suffix(manifest) == "cann9.3.0.20261203200000"
    assert tilelang_tag(manifest) == "tl0115"
    assert cache_version(manifest) == f"26.12.0+{cache_patch_dot}cann9.3.0.20261203200000.tl0115"

    for name, spec in manifest["packages"].items():
        version = package_version(manifest, spec["base_version"], spec["commit"], spec=spec)
        assert version == f"{spec['base_version']}+g{spec['commit'][:7]}{patch_dot}.cann9.3.0.20261203200000", (
            f"{name}: unexpected version {version}"
        )

    # Verify fallback without patch_rev and explicit CLI override precedence.
    no_patch_manifest = {**manifest, "patch_rev": ""}
    assert cache_version(no_patch_manifest) == "26.12.0+cann9.3.0.20261203200000.tl0115"
    assert cache_version(manifest, "p9") == "26.12.0+p9.cann9.3.0.20261203200000.tl0115"
    assert effective_patch_rev(manifest, {"patch_rev": "p8"}, "") == "p8"
    assert effective_patch_rev(manifest, {"patch_rev": "p8"}, "p9") == "p9"


def test_injected_cann_baseline_overrides_manifest(monkeypatch):
    import sys

    sys.path.insert(0, str(REPO_ROOT / "build"))
    from common import cache_version, cann_baseline, cann_image, cann_suffix, package_version

    manifest = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))
    patch_rev = manifest.get("patch_rev", "")
    patch_dot = f".{patch_rev}" if patch_rev else ""
    cache_patch_dot = f"{patch_rev}." if patch_rev else ""

    monkeypatch.setenv("DEEP_CANN_VERSION", "9.4.0-beta.2")
    monkeypatch.setenv("DEEP_CANN_BUILD", "20270101000000")
    monkeypatch.setenv("DEEP_CANN_IMAGE", "swr.example/cann:9.4.0-beta.2_20270101000000-950-ubuntu22.04-py3.12")

    assert cann_baseline(manifest) == ("9.4.0-beta.2", "20270101000000")
    assert cann_suffix(manifest) == "cann9.4.0.beta.2.20270101000000"
    assert cann_image().endswith("9.4.0-beta.2_20270101000000-950-ubuntu22.04-py3.12")
    assert cache_version(manifest) == f"26.12.0+{cache_patch_dot}cann9.4.0.beta.2.20270101000000.tl0115"
    assert (
        package_version(manifest, "0.1.6", "fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7")
        == f"0.1.6+gfd5d22d{patch_dot}.cann9.4.0.beta.2.20270101000000"
    )


def test_injected_cann_without_build_drops_timestamp(monkeypatch):
    import sys

    sys.path.insert(0, str(REPO_ROOT / "build"))
    from common import cann_baseline, cann_suffix

    manifest = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))

    # A formal release tag has no timestamp; the empty build must still override
    # the manifest's night build instead of being ignored as falsy.
    monkeypatch.setenv("DEEP_CANN_VERSION", "9.3.0-beta.2")
    monkeypatch.delenv("DEEP_CANN_BUILD", raising=False)
    monkeypatch.setenv("DEEP_CANN_BUILD", "")

    assert cann_baseline(manifest) == ("9.3.0-beta.2", "")
    assert cann_suffix(manifest) == "cann9.3.0.beta.2"


def test_cann_version_core_ignores_patch_and_prerelease_suffixes():
    import pytest
    import sys

    sys.path.insert(0, str(REPO_ROOT / "build"))
    from common import cann_version_core

    # Nightly image tags omit the patch marker that the toolkit reports.
    assert cann_version_core("9.3.0") == (9, 3, 0)
    assert cann_version_core("9.3.0.P253") == (9, 3, 0)
    assert cann_version_core("9.3.0-beta.2") == (9, 3, 0)
    assert cann_version_core(" 9.3.0 ") == (9, 3, 0)
    assert cann_version_core("9.3.1.P1") == (9, 3, 1)
    assert cann_version_core("9.3.1.P1") != cann_version_core("9.3.0.P253")

    with pytest.raises(ValueError, match="cannot parse CANN version"):
        cann_version_core("latest")


def test_wheel_abi_gate_rejects_empty_native_wheel(tmp_path):
    import sys
    from zipfile import ZipFile

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_wheel_abi import verify_wheel

    empty_native = (
        tmp_path / "deep_gemm_ascend-0.1.6+gfd5d22d.cann9.3.0.20261203200000-cp312-cp312-manylinux_2_35_aarch64.whl"
    )
    with ZipFile(empty_native, "w") as zf:
        zf.writestr("deep_gemm/__init__.py", "")
    errs = verify_wheel(empty_native, max_glibc=(2, 35))
    assert any("expected native .so payload" in e for e in errs), f"Expected rejection, got: {errs}"


def test_replace_exact_fails_on_drift():
    import pytest
    import sys

    sys.path.insert(0, str(REPO_ROOT / "build"))
    from common import replace_exact

    assert replace_exact("a=1\nb=2", "a=1", "a=9") == "a=9\nb=2"
    with pytest.raises(RuntimeError):
        replace_exact("a=2", "a=1", "a=9")


def test_deepep_source_patch_order(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "build"))
    from build_deep_ep import SOURCE_PATCHES

    manifest = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))
    patches = manifest["packages"]["deep-ep-ascend"]["patches"]
    assert SOURCE_PATCHES == tuple(name for name in patches if name.endswith(".patch"))
    assert SOURCE_PATCHES.index("deepep_cpu_offload.patch") < SOURCE_PATCHES.index("deepep_direct_clos_eid.patch")


def test_flashmla_36core_patch_registered_and_dynamic_num_sm(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "build"))
    from build_flash_mla import SOURCE_PATCHES

    manifest = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))
    patches = manifest["packages"]["flash-mla-ascend"]["patches"]
    assert SOURCE_PATCHES == tuple(patches)
    assert "flashmla_36core_compat.patch" in patches

    patch_text = (REPO_ROOT / "patches" / "flashmla_36core_compat.patch").read_text(encoding="utf-8")
    assert "q_tokens_per_job_step" in patch_text
    assert "min(total_q * NUM_HEAD_SPLITS, (uint32_t)params.num_sm)" in patch_text
    assert "--patches" in (REPO_ROOT / "scripts" / "build_all.sh").read_text(encoding="utf-8")


def test_precompile_tilelang_covers_fp4_index_kv_format():
    src = (REPO_ROOT / "build" / "precompile_tilelang.py").read_text(encoding="utf-8")
    assert "FP4_INDEX_KV_FORMAT" in src
    assert "index_batch_size=b" in src
    for pair in ("(32, 1)", "(32, 4)", "(64, 1)", "(64, 4)", "(128, 1)"):
        assert pair in src, f"Missing FP4_INDEX_KV_FORMAT (page_rows, batch)={pair}"


def test_compiler_hash_patches_strip_installed_dir_and_canonicalize():
    manifest = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))
    for pkg, patch_name, builder in (
        ("deep-gemm-ascend", "deepgemm_compiler_hash.patch", "build_deep_gemm.py"),
        ("deep-ep-ascend", "deepep_compiler_hash.patch", "build_deep_ep.py"),
    ):
        assert patch_name in manifest["packages"][pkg]["patches"]
        assert patch_name in (REPO_ROOT / "build" / builder).read_text(encoding="utf-8")
        patch_text = (REPO_ROOT / "patches" / patch_name).read_text(encoding="utf-8")
        assert 'starts_with("InstalledDir:")' in patch_text
        assert "weakly_canonical" in patch_text


def test_precompile_deepgemm_covers_small_qkv_full_lmhead_image_bias_and_transform_sf():
    import sys
    from types import SimpleNamespace

    sys.path.insert(0, str(REPO_ROOT / "build"))
    import precompile_deepep as pe
    import precompile_deepgemm as pg

    assert pg.PREFILL_MAX_ROWS == 32768
    assert pg.PREFILL_ROW_STEP == 16
    assert pg.PREFILL_ROWS == tuple(range(1040, 32769, 16))
    assert len(pg.PREFILL_ROWS) == 1984
    assert pg.GEMM_ROWS == tuple(range(1, 1025)) + pg.PREFILL_ROWS
    assert len(pg.GEMM_ROWS) == 3008
    assert pg.GATE_ROWS == pg.GEMM_ROWS
    assert pg.LMHEAD_ROWS == pg.GEMM_ROWS
    assert 1 in pg.GEMM_ROWS and 128 in pg.GEMM_ROWS and 512 in pg.GEMM_ROWS and 1024 in pg.GEMM_ROWS
    assert 5120 in pg.GEMM_ROWS and 12672 in pg.GEMM_ROWS and 16384 in pg.GEMM_ROWS and 32768 in pg.GEMM_ROWS

    assert 5120 in pg.MOE_RANK_MAX_TOKENS[8] and 16384 in pg.MOE_RANK_MAX_TOKENS[8] and 32768 in pg.MOE_RANK_MAX_TOKENS[8]
    for ep, caps in pg.MOE_RANK_MAX_TOKENS.items():
        assert 384 in caps, f"Missing Decode mnbt=384 for MegaMoE EP{ep}"

    assert pe.ENGRAM_DP_MAX_TOKENS[8] == pg.MOE_RANK_MAX_TOKENS[8]
    assert pe._part_entries(8) == [48000800, 48002112]
    for dp, caps in pe.ENGRAM_DP_MAX_TOKENS.items():
        assert 384 in caps, f"Missing Decode mnbt=384 for DeepEP DP{dp}"

    # Verify MegaMoE task emission with a mock DeepGEMM module (covers EP8 400/416 EPLB, shared_base, 32K, low_latency, fp8xfp4/fp4xfp4)
    moe_calls: list[dict] = []
    mock_dg = SimpleNamespace(_C=SimpleNamespace(compile_mega_moe_offline=lambda **kw: moe_calls.append(kw)))
    for name, fn in pg._build_mega_gate_and_moe_tasks(mock_dg):
        if name.startswith("PR24148:MegaMoE["):
            fn()
    assert len(moe_calls) == 464
    assert all(c["mma_type"] != "fp4xfp4_full" for c in moe_calls)
    for mma_type in ("fp8xfp4", "fp4xfp4"):
        typed = [c for c in moe_calls if c["mma_type"] == mma_type]
        assert len(typed) == 232
        for eplb_experts in (400, 416):
            assert any(
                c["num_ranks"] == 8 and c["num_experts"] == eplb_experts and c["num_max_tokens_per_rank"] == 32768
                and c["base_num_experts"] == 0 and c["low_latency"] is False
                for c in typed
            )
            assert any(
                c["num_ranks"] == 8 and c["num_experts"] == 128 and c["num_max_tokens_per_rank"] == 32768
                and c["base_num_experts"] == eplb_experts and c["base_num_topk"] == 6 and c["low_latency"] is False
                for c in typed
            )
            assert any(
                c["num_ranks"] == 8 and c["num_experts"] == eplb_experts and c["num_max_tokens_per_rank"] == 2048
                and c["low_latency"] is True
                for c in typed
            )
            # EPLB 400/416 stays scoped to EP8
            assert all(
                c["num_ranks"] == 8
                for c in typed
                if c["num_experts"] == eplb_experts or c["base_num_experts"] == eplb_experts
            )
    assert all(not c["low_latency"] for c in moe_calls if c["num_max_tokens_per_rank"] > 4096)

    src = (REPO_ROOT / "build" / "precompile_deepgemm.py").read_text(encoding="utf-8")
    assert "PR24599:TransformSF" in src
    assert "transform_sf_into_required_layout" in src
    assert "has_image_bias" in src


def test_precompile_deepgemm_emits_non_paged_mqa_fp4_and_fp8(monkeypatch):
    import contextlib
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(REPO_ROOT / "build"))
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests"))
    import precompile_deepgemm as pg
    import test_cache_integrity as tci

    assert "mqa_logits" in tci.REQUIRED_DG_FAMILIES

    def _fake_tensor(shape, dtype, stride=None):
        return SimpleNamespace(shape=tuple(shape), dtype=dtype, stride=tuple(stride) if stride is not None else None)

    fake_torch = SimpleNamespace(
        int8="int8",
        int16="int16",
        int32="int32",
        bfloat16="bfloat16",
        float8_e4m3fn="float8_e4m3fn",
        device=lambda name: contextlib.nullcontext(name),
        empty=lambda shape, dtype: _fake_tensor(shape, dtype),
        empty_strided=lambda shape, stride, dtype: _fake_tensor(shape, dtype, stride),
    )
    monkeypatch.setattr(pg, "torch", fake_torch, raising=False)

    mqa_calls: list[tuple] = []
    mock_dg = SimpleNamespace(fp8_fp4_mqa_logits=lambda *args: mqa_calls.append(args))
    dense_tasks = [(name, fn) for name, fn in pg._build_mqa_tasks(mock_dg) if name == "PR24482:DenseMQA"]
    assert len(dense_tasks) == 1
    dense_tasks[0][1]()

    assert len(mqa_calls) == 2
    by_dtype = {call[0][0].dtype: call for call in mqa_calls}
    assert set(by_dtype.keys()) == {"int8", "float8_e4m3fn"}

    for dtype, expected_dim in (("int8", 64), ("float8_e4m3fn", 128)):
        (q, q_sf), (kv, kv_sf), weights, cu_start, cu_end, max_seqlen_k = by_dtype[dtype]
        q_tokens, heads, q_dim = q.shape
        kv_tokens, kv_dim = kv.shape
        assert heads == 32 and q_dim == expected_dim and kv_dim == expected_dim
        assert q_tokens * heads != kv_tokens
        assert kv.dtype == dtype
        assert q_sf.shape == (q_tokens * heads, 2) and q_sf.dtype == "int16" and q_sf.stride == (1, q_tokens * heads)
        assert kv_sf.shape == (kv_tokens, 2) and kv_sf.dtype == "int16" and kv_sf.stride == (1, kv_tokens)
        assert weights.shape == (q_tokens, heads) and weights.dtype == "bfloat16"
        assert cu_start.shape == (q_tokens,) and cu_start.dtype == "int32"
        assert cu_end.shape == (q_tokens,) and cu_end.dtype == "int32"
        assert max_seqlen_k == kv_tokens


def test_cache_integrity_checks_non_paged_mqa_signatures(tmp_path, monkeypatch):
    import pytest
    from zipfile import ZipFile

    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests"))
    import test_cache_integrity as tci

    def _build_wheel(path: Path, mqa_entries: list[tuple[str, str]]) -> Path:
        root = "deep_jit_cache_a5/cache"
        dg_count = (len(tci.REQUIRED_DG_FAMILIES) - 1) + len(mqa_entries)
        with ZipFile(path, "w") as zf:
            zf.writestr("deep_jit_cache_a5/__init__.py", "")
            zf.writestr(
                f"{root}/manifest.json",
                json.dumps({"release_tag": "test", "counts": {"dg_jit": dg_count, "tilelang": 1, "ep_jit": 1}}),
            )
            zf.writestr(
                f"{root}/dg_jit/manifest.json",
                json.dumps({"core_configs": [[32, 64], [36, 72]], "covered_ep_sizes": [8, 16, 32, 64, 128]}),
            )
            for fam in sorted(tci.REQUIRED_DG_FAMILIES - {"mqa_logits"}):
                zf.writestr(f"{root}/dg_jit/cache/{fam}.0000/.committed", "")
                zf.writestr(f"{root}/dg_jit/cache/{fam}.0000/kernel.o", b"ELF")
            for idx, (is_fp4, cores) in enumerate(mqa_entries):
                key = f"mqa_logits.{idx:04d}"
                zf.writestr(f"{root}/dg_jit/cache/{key}/.committed", "")
                zf.writestr(f"{root}/dg_jit/cache/{key}/kernel.o", b"ELF")
                zf.writestr(
                    f"{root}/dg_jit/cache/{key}/kernel.asc",
                    f"auto p = reinterpret_cast<void*>(&mqa_logits_impl<{is_fp4}, 32, 128, 512, 64, 2, 2, 4, {cores}>);\n",
                )
            zf.writestr(f"{root}/tilelang/k/ascend-binaries/x/k.aibin", b"AIBIN")
            zf.writestr(f"{root}/ep_jit/cache/engram.0000/.committed", "")
            zf.writestr(f"{root}/ep_jit/cache/engram.0000/kernel.o", b"ELF")
        return path

    good = _build_wheel(
        tmp_path / "good.whl",
        [("true", "32"), ("false", "32"), ("true", "36"), ("false", "36")],
    )
    tci.verify_bundle(good, run_dg_scan=False)

    missing_fp8_36 = _build_wheel(
        tmp_path / "missing.whl",
        [("true", "32"), ("false", "32"), ("true", "36")],
    )
    with pytest.raises(AssertionError, match="Missing non-paged mqa_logits signatures"):
        tci.verify_bundle(missing_fp8_36, run_dg_scan=False)


def test_deepgemm_a4w4_patch_declared_and_clean():
    manifest = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))
    patch_name = "deepgemm_a4w4_megamoe.patch"
    patches = manifest["packages"]["deep-gemm-ascend"]["patches"]
    assert patch_name in patches
    assert patches.index(patch_name) > patches.index("deepgemm_compiler_hash.patch")
    assert patch_name in (REPO_ROOT / "build" / "build_deep_gemm.py").read_text(encoding="utf-8")
    patch_text = (REPO_ROOT / "patches" / patch_name).read_text(encoding="utf-8")
    assert "fp4xfp4" in patch_text
    assert "fp4xfp4_full" in patch_text
    assert "is_fp4_l2_act" in patch_text
    assert "bf16_mx_quant_into" in patch_text
    assert "round_to_e2m1_x2" not in patch_text
    assert "get_symm_buffer_size_for_mega_moe" in patch_text
    assert "y_fp4" in patch_text
    assert "fp8_scale_alg" in patch_text
    assert 'py::arg("base_num_topk") = 0, py::arg("mma_type") = "fp8xfp4"' in patch_text
    assert "config.is_fp4_act and config.num_max_tokens_per_rank <= 512" in patch_text


def test_precompile_deepgemm_emits_mega_mhc_fp4_and_fp8_scale_alg0(monkeypatch):
    import contextlib
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(REPO_ROOT / "build"))
    import precompile_deepgemm as pg

    def _fake_tensor(shape, dtype, stride=None):
        return SimpleNamespace(shape=tuple(shape), dtype=dtype, stride=tuple(stride) if stride is not None else None)

    fake_torch = SimpleNamespace(
        int8="int8",
        int16="int16",
        float32="float32",
        bfloat16="bfloat16",
        float8_e4m3fn="float8_e4m3fn",
        device=lambda name: contextlib.nullcontext(name),
        empty=lambda shape, dtype: _fake_tensor(shape, dtype),
        empty_like=lambda tensor: _fake_tensor(tensor.shape, tensor.dtype, tensor.stride),
        empty_strided=lambda shape, stride, dtype: _fake_tensor(shape, dtype, stride),
    )
    monkeypatch.setattr(pg, "torch", fake_torch, raising=False)

    calls_by_mode: dict[str, list[dict]] = {}
    for mode in ("bf16", "fp8_routed", "fp8_gemm", "fp4_only", "fp4_fp8_routed_alg0"):
        recorded: list[dict] = []
        mock_dg = SimpleNamespace(mega_mhc=lambda *args, **kw: recorded.append(kw))
        tasks = [(name, fn) for name, fn in pg._build_mega_mhc_tasks(mock_dg) if f"[{mode}," in name]
        assert tasks, f"Missing MegaMHC precompile tasks for mode={mode}"
        tasks[0][1]()
        calls_by_mode[mode] = recorded

    fp4_only = calls_by_mode["fp4_only"][0]
    assert fp4_only["y_fp8"] is None and fp4_only["y_routed_sf"] is None
    assert fp4_only["y_fp4"].dtype == "int8" and fp4_only["y_fp4"].shape[1] == pg.HIDDEN_SIZE // 2
    assert fp4_only["y_fp4_routed_sf"].dtype == "int16"
    assert "fp8_scale_alg" not in fp4_only

    fp4_fp8 = calls_by_mode["fp4_fp8_routed_alg0"][0]
    assert fp4_fp8["y_fp8"].dtype == "float8_e4m3fn"
    assert fp4_fp8["y_routed_sf"].dtype == "int16"
    assert fp4_fp8["y_fp4"].dtype == "int8"
    assert fp4_fp8["y_fp4_routed_sf"].dtype == "int16"
    assert fp4_fp8["fp8_scale_alg"] == 0

    for legacy_mode in ("bf16", "fp8_routed", "fp8_gemm"):
        legacy = calls_by_mode[legacy_mode][0]
        assert "y_fp4" not in legacy and "fp8_scale_alg" not in legacy
