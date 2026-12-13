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
    from common import cache_version, cann_suffix, package_version, tilelang_tag

    manifest = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))
    target = manifest["target"]
    assert re.fullmatch(r"\d{14}", target["cann_build"])
    assert cann_suffix(manifest) == f"cann{target['cann']}.{target['cann_build']}"
    assert cann_suffix(manifest) == "cann9.3.0.20261203200000"
    assert tilelang_tag(manifest) == "tl0115"
    assert cache_version(manifest) == "26.12.0+cann9.3.0.20261203200000.tl0115"

    for name, spec in manifest["packages"].items():
        version = package_version(manifest, spec["base_version"], spec["commit"])
        assert version == f"{spec['base_version']}+g{spec['commit'][:7]}.cann9.3.0.20261203200000", (
            f"{name}: unexpected version {version}"
        )


def test_injected_cann_baseline_overrides_manifest(monkeypatch):
    import sys

    sys.path.insert(0, str(REPO_ROOT / "build"))
    from common import cache_version, cann_baseline, cann_image, cann_suffix, package_version

    manifest = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))

    monkeypatch.setenv("DEEP_CANN_VERSION", "9.4.0-beta.2")
    monkeypatch.setenv("DEEP_CANN_BUILD", "20270101000000")
    monkeypatch.setenv("DEEP_CANN_IMAGE", "swr.example/cann:9.4.0-beta.2_20270101000000-950-ubuntu22.04-py3.12")

    assert cann_baseline(manifest) == ("9.4.0-beta.2", "20270101000000")
    assert cann_suffix(manifest) == "cann9.4.0.beta.2.20270101000000"
    assert cann_image().endswith("9.4.0-beta.2_20270101000000-950-ubuntu22.04-py3.12")
    assert cache_version(manifest) == "26.12.0+cann9.4.0.beta.2.20270101000000.tl0115"
    assert (
        package_version(manifest, "0.1.6", "fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7")
        == "0.1.6+gfd5d22d.cann9.4.0.beta.2.20270101000000"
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

    sys.path.insert(0, str(REPO_ROOT / "build"))
    import precompile_deepep as pe
    import precompile_deepgemm as pg

    assert 1 in pg.LMHEAD_ROWS and 128 in pg.LMHEAD_ROWS and 512 in pg.LMHEAD_ROWS and 1024 in pg.LMHEAD_ROWS
    assert 5120 in pg.LMHEAD_ROWS and 16384 in pg.LMHEAD_ROWS
    assert 5120 in pg.GATE_ROWS and 12672 in pg.GATE_ROWS and 16384 in pg.GATE_ROWS
    assert pg.PREFILL_ROW_STEP == 16
    assert pg.PREFILL_ROWS[0] == 1040 and pg.PREFILL_ROWS[-1] == 16384 and len(pg.PREFILL_ROWS) == 960
    qkv_prefill_rows = [
        rows
        for start in range(1024 + pg.PREFILL_ROW_STEP, pg.PREFILL_QKV_MAX_ROWS + 1, 512)
        for rows in range(start, min(start + 512 - pg.PREFILL_ROW_STEP, pg.PREFILL_QKV_MAX_ROWS) + 1, pg.PREFILL_ROW_STEP)
    ]
    assert tuple(qkv_prefill_rows) == pg.PREFILL_ROWS
    assert 5120 in pg.MOE_RANK_MAX_TOKENS[8] and 16384 in pg.MOE_RANK_MAX_TOKENS[8]
    for ep, caps in pg.MOE_RANK_MAX_TOKENS.items():
        assert 384 in caps, f"Missing Decode mnbt=384 for MegaMoE EP{ep}"
    for dp, caps in pe.ENGRAM_DP_MAX_TOKENS.items():
        assert 384 in caps, f"Missing Decode mnbt=384 for DeepEP DP{dp}"
    src = (REPO_ROOT / "build" / "precompile_deepgemm.py").read_text(encoding="utf-8")
    assert "PR24599:TransformSF" in src
    assert "transform_sf_into_required_layout" in src
    assert "has_image_bias" in src
    assert "range(1, 1025, 256)" in src
    assert "range(s, e + 1, PREFILL_ROW_STEP)" in src
