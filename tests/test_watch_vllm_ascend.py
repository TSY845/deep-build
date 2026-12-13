#!/usr/bin/env python3
"""L1 unit tests for scripts/watch_vllm_ascend.py (no docker, no network)."""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "build"))

import common  # noqa: E402
import select_packages  # noqa: E402
import watch_vllm_ascend as watcher  # noqa: E402

MAINLAND = "swr.cn-north-12.myhuaweicloud.com/atlas_inference/cann"
HK = "swr.ap-southeast-1.myhuaweicloud.com/base_image/ascend-ci/atlas_inference/cann"
SAMPLE_TAG = "9.3.0_20261210144800-950-ubuntu22.04-py3.12"
SAMPLE_HK_IMAGE = f"{HK}:{SAMPLE_TAG}"


def test_extract_added_from_images() -> None:
    patch = "\n".join(
        [
            "--- a/Dockerfile.a5",
            "+++ b/Dockerfile.a5",
            "@@ -16,4 +16,4 @@",
            " # comment",
            f"-FROM {MAINLAND}:9.3.0_20261203200000-950-ubuntu22.04-py3.12",
            f"+FROM {MAINLAND}:{SAMPLE_TAG}",
            " ENV DEBIAN_FRONTEND=noninteractive",
            f"+FROM --platform=linux/arm64 {HK}:9.3.0_20261211000000-950-ubuntu22.04-py3.12 AS builder",
        ]
    )
    assert watcher.extract_added_from_images(patch) == [
        f"{MAINLAND}:{SAMPLE_TAG}",
        f"{HK}:9.3.0_20261211000000-950-ubuntu22.04-py3.12",
    ]


def test_extract_added_from_images_ignores_unchanged_from() -> None:
    patch = "\n".join(
        [
            "@@ -18,4 +18,5 @@",
            f" FROM {MAINLAND}:9.3.0_20261203200000-950-ubuntu22.04-py3.12",
            "+RUN echo hello",
        ]
    )
    assert watcher.extract_added_from_images(patch) == []


@pytest.mark.parametrize(
    ("raw_ref", "expected_tag", "expected_suffix"),
    [
        (
            f"{MAINLAND}:{SAMPLE_TAG}",
            SAMPLE_TAG,
            "cann9.3.0.20261210144800",
        ),
        (
            f"{HK}:{SAMPLE_TAG}@sha256:deadbeef",
            SAMPLE_TAG,
            "cann9.3.0.20261210144800",
        ),
        (
            f"{MAINLAND}:9.3.0_20261210144800-950-openeuler24.03-py3.12",
            SAMPLE_TAG,
            "cann9.3.0.20261210144800",
        ),
        (
            f"{MAINLAND}:9.3.0-beta.2-950-openeuler24.03-py3.12",
            "9.3.0-beta.2-950-ubuntu22.04-py3.12",
            "cann9.3.0.beta.2",
        ),
    ],
)
def test_normalize_cann_build_image_valid(raw_ref: str, expected_tag: str, expected_suffix: str) -> None:
    res = watcher.normalize_cann_build_image(raw_ref)
    assert res is not None
    hk_image, baseline = res
    assert hk_image == f"{HK}:{expected_tag}"
    assert baseline["tag"] == expected_tag
    assert baseline["suffix"] == expected_suffix


@pytest.mark.parametrize(
    "raw_ref",
    [
        # Untrusted attacker registry must never be accepted.
        f"evil.example.com/atlas_inference/cann:{SAMPLE_TAG}",
        f"swr.cn-north-12.myhuaweicloud.com/evil/cann:{SAMPLE_TAG}",
        # Unsupported OS (Ubuntu 24.04 has glibc > 2.35).
        f"{MAINLAND}:9.3.0_20261210144800-950-ubuntu24.04-py3.12",
        # Wrong SoC / Python / unparseable tag.
        f"{MAINLAND}:9.3.0_20261210144800-910b-ubuntu22.04-py3.12",
        f"{MAINLAND}:9.3.0_20261210144800-950-ubuntu22.04-py3.11",
        f"{MAINLAND}:latest",
        f"{MAINLAND}@sha256:deadbeef",
    ],
)
def test_normalize_cann_build_image_rejects_untrusted_or_incompatible(raw_ref: str) -> None:
    assert watcher.normalize_cann_build_image(raw_ref) is None


@pytest.mark.parametrize(
    ("version", "build", "expected"),
    [
        ("9.3.0", "20261210144800", True),
        ("9.3.0", "20261203200000", True),
        ("9.3.0", "", True),  # formal 9.3.0 >= 9.3.0 nightly
        ("9.4.0", "20260101000000", True),
        ("9.3.0", "20261113161300", False),  # downgrade below manifest
        ("9.3.0-beta.2", "", False),  # prerelease < 9.3.0
        ("9.2.1", "20261215000000", False),
    ],
)
def test_is_cann_at_least_baseline(version: str, build: str, expected: bool) -> None:
    manifest = common.load_manifest()
    assert watcher.is_cann_at_least_baseline(version, build, manifest) is expected


def test_is_compatible_wheel_validates_python_abi_and_platform() -> None:
    ver = "0.1.6+gfd5d22d.cann9.3.0.20261210144800"
    assert watcher.is_compatible_wheel(
        f"deep_gemm_ascend-{ver}-cp312-cp312-manylinux_2_35_aarch64.whl",
        dist_name="deep_gemm_ascend",
        version=ver,
    )
    assert watcher.is_compatible_wheel(
        f"flash_mla_ascend-{ver}-py3-none-manylinux_2_34_aarch64.manylinux_2_35_aarch64.whl",
        dist_name="flash_mla_ascend",
        version=ver,
    )
    assert watcher.is_compatible_wheel(
        f"tile_kernels-{ver}-py3-none-any.whl",
        dist_name="tile_kernels",
        version=ver,
    )
    # Reject wrong Python, wrong arch, or glibc > 2.35.
    assert not watcher.is_compatible_wheel(
        f"deep_gemm_ascend-{ver}-cp311-cp311-manylinux_2_35_x86_64.whl",
        dist_name="deep_gemm_ascend",
        version=ver,
    )
    assert not watcher.is_compatible_wheel(
        f"deep_gemm_ascend-{ver}-cp312-cp312-manylinux_2_35_x86_64.whl",
        dist_name="deep_gemm_ascend",
        version=ver,
    )
    assert not watcher.is_compatible_wheel(
        f"deep_gemm_ascend-{ver}-cp312-cp312-manylinux_2_39_aarch64.whl",
        dist_name="deep_gemm_ascend",
        version=ver,
    )


def test_parse_simple_index_wheels_decodes_plus() -> None:
    html_text = """
    <a href="deep_gemm_ascend-0.1.6%2Bgfd5d22d.cann9.3.0.20261210144800-cp312-cp312-manylinux_2_35_aarch64.whl">whl</a>
    <a href="deep_jit_cache_a5-26.12.0+cann9.3.0.20261210144800.tl0115-py3-none-manylinux_2_35_aarch64.whl#sha256=abc">cache</a>
    """
    wheels = watcher.parse_simple_index_wheels(html_text)
    assert wheels == [
        "deep_gemm_ascend-0.1.6+gfd5d22d.cann9.3.0.20261210144800-cp312-cp312-manylinux_2_35_aarch64.whl",
        "deep_jit_cache_a5-26.12.0+cann9.3.0.20261210144800.tl0115-py3-none-manylinux_2_35_aarch64.whl",
    ]


def test_find_missing_wheels_caches_and_rejects_incompatible_arch() -> None:
    manifest = common.load_manifest()
    suffix = "cann9.3.0.20261210144800"
    specs = watcher.expected_wheel_specs(manifest, suffix)
    assert len(specs) == 6
    calls: list[str] = []

    def http_all_present(url: str):
        calls.append(url)
        project = url.rstrip("/").rsplit("/", 1)[-1]
        dist, ver = specs[project]
        whl = f"{dist}-{ver}-cp312-cp312-manylinux_2_35_aarch64.whl"
        if project == "tile-kernels":
            whl = f"{dist}-{ver}-py3-none-any.whl"
        elif project == "flash-mla-ascend":
            whl = f"{dist}-{ver}-py3-none-manylinux_2_34_aarch64.manylinux_2_35_aarch64.whl"
        elif project == "deep-jit-cache-a5":
            whl = f"{dist}-{ver}-py3-none-manylinux_2_35_aarch64.whl"
        return 200, f'<a href="{whl}">{whl}</a>'.encode("utf-8")

    cache: dict[str, list[str]] = {}
    assert watcher.find_missing_wheels(manifest, suffix, index_cache=cache, http_get=http_all_present) == []
    assert len(calls) == 6
    # Second check reuses cache without extra HTTP calls.
    assert watcher.find_missing_wheels(manifest, suffix, index_cache=cache, http_get=http_all_present) == []
    assert len(calls) == 6

    # Incompatible x86_64 cp311 wheels must NOT satisfy A5 aarch64 cp312.
    def http_wrong_arch(url: str):
        project = url.rstrip("/").rsplit("/", 1)[-1]
        dist, ver = specs[project]
        whl = f"{dist}-{ver}-cp311-cp311-manylinux_2_35_x86_64.whl"
        return 200, f'<a href="{whl}">{whl}</a>'.encode("utf-8")

    assert set(watcher.find_missing_wheels(manifest, suffix, http_get=http_wrong_arch)) == set(specs)

    def http_error(url: str):
        return 503, b"Service Unavailable"

    with pytest.raises(watcher.WatcherError):
        watcher.find_missing_wheels(manifest, suffix, http_get=http_error)


def test_swr_tag_exists_with_cached_token() -> None:
    auth_calls = 0

    def make_req(manifest_status: int):
        def _req(url: str, *, method: str = "GET", headers=None, json_body=None, timeout=20):
            nonlocal auth_calls
            if "registry/auth" in url:
                auth_calls += 1
                return 200, json.dumps({"token": "tok"}).encode("utf-8")
            assert method == "HEAD"
            assert headers["Authorization"] == "Bearer tok"
            return manifest_status, b""

        return _req

    tok = watcher.fetch_swr_token(http_req=make_req(200))
    assert watcher.swr_tag_exists(SAMPLE_TAG, swr_token=tok, http_req=make_req(200)) is True
    assert watcher.swr_tag_exists(SAMPLE_TAG, swr_token=tok, http_req=make_req(404)) is False
    assert auth_calls == 1
    with pytest.raises(watcher.WatcherError):
        watcher.swr_tag_exists(SAMPLE_TAG, swr_token=tok, http_req=make_req(500))


def test_list_candidate_prs_filters_draft_branch_trust_and_multipage_rest() -> None:
    now = datetime(2026, 12, 13, 6, 0, 0, tzinfo=timezone.utc)
    recent_ts = (now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    stale_ts = (now - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def fake_graphql(query, variables, token):
        return {
            "repository": {
                "pullRequests": {
                    "nodes": [
                        {
                            "number": 101,
                            "title": "Bump CANN on release branch",
                            "url": "https://github.com/vllm-project/vllm-ascend/pull/101",
                            "updatedAt": recent_ts,
                            "isDraft": False,
                            "authorAssociation": "CONTRIBUTOR",
                            "baseRefName": "releases/v0.34.0",
                            "files": {"pageInfo": {"hasNextPage": False}, "nodes": [{"path": "Dockerfile.a5"}]},
                        },
                        {
                            "number": 102,
                            "title": "Draft debug PR",
                            "url": "https://github.com/vllm-project/vllm-ascend/pull/102",
                            "updatedAt": recent_ts,
                            "isDraft": True,
                            "authorAssociation": "CONTRIBUTOR",
                            "baseRefName": "main",
                            "files": {"pageInfo": {"hasNextPage": False}, "nodes": [{"path": "Dockerfile.a5"}]},
                        },
                        {
                            "number": 103,
                            "title": "Feature branch PR",
                            "url": "https://github.com/vllm-project/vllm-ascend/pull/103",
                            "updatedAt": recent_ts,
                            "isDraft": False,
                            "authorAssociation": "MEMBER",
                            "baseRefName": "feat/experimental",
                            "files": {"pageInfo": {"hasNextPage": False}, "nodes": [{"path": "Dockerfile.a5"}]},
                        },
                        {
                            "number": 104,
                            "title": "Large PR with Dockerfile.a5.openEuler on REST page 2",
                            "url": "https://github.com/vllm-project/vllm-ascend/pull/104",
                            "updatedAt": recent_ts,
                            "isDraft": False,
                            "authorAssociation": "MEMBER",
                            "baseRefName": "main",
                            "files": {"pageInfo": {"hasNextPage": True}, "nodes": [{"path": "README.md"}]},
                        },
                        {
                            "number": 105,
                            "title": "Stale PR",
                            "url": "https://github.com/vllm-project/vllm-ascend/pull/105",
                            "updatedAt": stale_ts,
                            "isDraft": False,
                            "authorAssociation": "MEMBER",
                            "baseRefName": "main",
                            "files": {"pageInfo": {"hasNextPage": False}, "nodes": [{"path": "Dockerfile.a5"}]},
                        },
                    ],
                    "pageInfo": {"hasNextPage": True, "endCursor": "c1"},
                }
            }
        }

    rest_calls: list[str] = []

    def fake_rest(path, token, *, method="GET", json_body=None):
        rest_calls.append(path)
        if path.endswith("&page=1"):
            return 200, [{"filename": f"src/file_{i}.py"} for i in range(100)]
        assert path.endswith("&page=2")
        return 200, [{"filename": "Dockerfile.a5.openEuler", "patch": f"+FROM {MAINLAND}:9.3.0_20261210144800-950-openeuler24.03-py3.12"}]

    prs, truncated = watcher.list_candidate_prs(
        owner="vllm-project",
        repo="vllm-ascend",
        token="tok",
        now=now,
        lookback_days=14,
        graphql_fn=fake_graphql,
        rest_fn=fake_rest,
    )
    assert truncated is False
    assert [p["number"] for p in prs] == [101, 104]
    assert len(rest_calls) == 2

    # extract_pr_cann_targets reuses cached _rest_files on PR #104 without refetching files list.
    found, warnings = watcher.extract_pr_cann_targets(
        "vllm-project",
        "vllm-ascend",
        prs[1],
        "tok",
        manifest=common.load_manifest(),
        rest_fn=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not refetch")),
        file_content_fn=lambda fname: 'RUN pip install "deep-jit-cache-a5===26.12.0+cann9.3.0.20261210144800.tl0115"\n',
    )
    assert warnings == []
    assert SAMPLE_HK_IMAGE in found


def test_dockerfile_uses_deep_build_and_skips_non_deep_build_pr() -> None:
    assert watcher.dockerfile_uses_deep_build('RUN pip install "deep-gemm-ascend===0.1.6"\n') is True
    assert watcher.dockerfile_uses_deep_build('RUN pip install "deep-jit-cache-a5===26.12.0"\n') is True
    assert watcher.dockerfile_uses_deep_build("# TODO: maybe add deep-jit-cache-a5 later\nFROM cann:9.3.0\n") is False
    assert watcher.dockerfile_uses_deep_build("FROM cann:9.3.0\nRUN pip install tilelang\n") is False

    pr = {
        "number": 25550,
        "_rest_files": [
            {
                "filename": "Dockerfile.a5",
                "patch": f"+FROM {MAINLAND}:{SAMPLE_TAG}",
            },
        ],
    }
    found, warnings = watcher.extract_pr_cann_targets(
        "vllm-project",
        "vllm-ascend",
        pr,
        "tok",
        manifest=common.load_manifest(),
        file_content_fn=lambda fname: f"FROM {MAINLAND}:{SAMPLE_TAG}\nRUN pip install vllm\n",
    )
    assert found == {}
    assert warnings == []


def test_extract_pr_cann_targets_warns_on_downgrade_and_missing_patch() -> None:
    pr = {
        "number": 999,
        "_rest_files": [
            {
                "filename": "Dockerfile.a5",
                "patch": f"+FROM {MAINLAND}:9.3.0_20261113161300-950-ubuntu22.04-py3.12",
            },
            {
                "filename": "Dockerfile.a5.openEuler",
                "patch": None,
            },
        ],
    }
    found, warnings = watcher.extract_pr_cann_targets(
        "vllm-project", "vllm-ascend", pr, "tok", manifest=common.load_manifest()
    )
    assert found == {}
    assert len(warnings) == 2
    assert any("downgrade" in w for w in warnings)
    assert any("unavailable" in w for w in warnings)


def test_build_dispatch_inputs_handles_full_and_partial_publication() -> None:
    all_pkgs = list(select_packages.ALL_PACKAGES)
    assert watcher.build_dispatch_inputs(SAMPLE_HK_IMAGE, all_pkgs) == {
        "build_image": SAMPLE_HK_IMAGE,
        "publish_obs": "true",
        "overwrite": "false",
    }
    # Only operator wheels missing -> dispatch only those operator flags with jit_cache=false.
    partial_ops = watcher.build_dispatch_inputs(SAMPLE_HK_IMAGE, ["deep-ep-ascend", "tile-kernels"])
    assert partial_ops == {
        "build_image": SAMPLE_HK_IMAGE,
        "publish_obs": "true",
        "overwrite": "false",
        "jit_cache": "false",
        "deep_gemm": "false",
        "deep_ep": "true",
        "deep_select": "false",
        "flash_mla": "false",
        "tile_kernels": "true",
    }
    # Cache missing while some operators already published -> unsafe under overwrite=false -> None.
    assert watcher.build_dispatch_inputs(SAMPLE_HK_IMAGE, ["deep-jit-cache-a5"]) is None


def test_classify_existing_ci_runs_digest_and_publish_job_awareness() -> None:
    now = datetime(2026, 12, 13, 6, 0, 0, tzinfo=timezone.utc)
    title_with_digest = f"{SAMPLE_HK_IMAGE}@sha256:abcdef1234 · main"

    # Active run with @sha256 digest matches canonical image.
    reason, _ = watcher.classify_existing_ci_runs(
        [{"id": 1, "head_branch": "main", "display_title": title_with_digest, "status": "in_progress", "head_sha": "aaa"}],
        build_image=SAMPLE_HK_IMAGE,
        target_ref="main",
        current_head_sha="bbb",
        now=now,
    )
    assert reason == "already-running"

    # Failed run on current SHA blocks retry loop; old SHA allows retry.
    reason, _ = watcher.classify_existing_ci_runs(
        [{"id": 2, "head_branch": "main", "display_title": title_with_digest, "status": "completed", "conclusion": "failure", "head_sha": "bbb"}],
        build_image=SAMPLE_HK_IMAGE,
        target_ref="main",
        current_head_sha="bbb",
        now=now,
    )
    assert reason == "failed-at-current-sha"

    reason, _ = watcher.classify_existing_ci_runs(
        [{"id": 3, "head_branch": "main", "display_title": title_with_digest, "status": "completed", "conclusion": "failure", "head_sha": "aaa"}],
        build_image=SAMPLE_HK_IMAGE,
        target_ref="main",
        current_head_sha="bbb",
        now=now,
    )
    assert reason is None

    # Successful run whose publish job succeeded -> published-awaiting-mirror (no repeat rebuild).
    old_done = (now - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    reason, _ = watcher.classify_existing_ci_runs(
        [{"id": 4, "head_branch": "main", "display_title": title_with_digest, "status": "completed", "conclusion": "success", "head_sha": "bbb", "updated_at": old_done}],
        build_image=SAMPLE_HK_IMAGE,
        target_ref="main",
        current_head_sha="bbb",
        now=now,
        publish_job_conclusion_fn=lambda run_id: "success",
    )
    assert reason == "published-awaiting-mirror"

    # Successful manual dry run (publish job skipped) -> safe to dispatch publishing run!
    reason, _ = watcher.classify_existing_ci_runs(
        [{"id": 5, "head_branch": "main", "display_title": title_with_digest, "status": "completed", "conclusion": "success", "head_sha": "bbb", "updated_at": old_done}],
        build_image=SAMPLE_HK_IMAGE,
        target_ref="main",
        current_head_sha="bbb",
        now=now,
        publish_job_conclusion_fn=lambda run_id: "skipped",
    )
    assert reason is None


def test_run_watch_end_to_end_dispatch_partial_and_limit_exhaustion(monkeypatch) -> None:
    manifest = common.load_manifest()
    all_pkgs = list(select_packages.ALL_PACKAGES)
    prs = [
        {"number": 201, "title": "Bump A (published)", "url": "https://example.com/201"},
        {"number": 202, "title": "Bump B (dispatch)", "url": "https://example.com/202"},
        {"number": 203, "title": "Bump C (deferred by limit)", "url": "https://example.com/203"},
        {"number": 204, "title": "Bump D (partial cache)", "url": "https://example.com/204"},
    ]
    tag_a = "9.3.0_20261210144800-950-ubuntu22.04-py3.12"
    tag_b = "9.3.0_20261211144800-950-ubuntu22.04-py3.12"
    tag_c = "9.3.0_20261212144800-950-ubuntu22.04-py3.12"
    tag_d = "9.3.0_20261213144800-950-ubuntu22.04-py3.12"

    monkeypatch.setattr(watcher, "list_candidate_prs", lambda **kw: (prs, False))
    pr_map = {
        201: ({f"{HK}:{tag_a}": {"tag": tag_a, "suffix": "cann9.3.0.20261210144800"}}, []),
        202: ({f"{HK}:{tag_b}": {"tag": tag_b, "suffix": "cann9.3.0.20261211144800"}}, []),
        203: ({f"{HK}:{tag_c}": {"tag": tag_c, "suffix": "cann9.3.0.20261212144800"}}, []),
        204: ({f"{HK}:{tag_d}": {"tag": tag_d, "suffix": "cann9.3.0.20261213144800"}}, []),
    }
    monkeypatch.setattr(watcher, "extract_pr_cann_targets", lambda o, r, pr, t, **kw: pr_map[pr["number"]])
    monkeypatch.setattr(watcher, "get_target_head_sha", lambda *a, **kw: "sha123")
    monkeypatch.setattr(watcher, "list_recent_ci_runs", lambda *a, **kw: [])

    def fake_missing(m, suffix, **kw):
        if suffix.endswith("20261210144800"):
            return []
        if suffix.endswith("20261213144800"):
            return ["deep-jit-cache-a5"]
        return all_pkgs

    monkeypatch.setattr(watcher, "find_missing_wheels", fake_missing)
    swr_checked: list[str] = []
    monkeypatch.setattr(watcher, "fetch_swr_token", lambda: "swr_tok")
    monkeypatch.setattr(watcher, "swr_tag_exists", lambda tag, **kw: (swr_checked.append(tag), True)[1])

    dispatched: list[dict] = []
    monkeypatch.setattr(watcher, "dispatch_ci_build", lambda repo, wf, ref, inputs, tok: dispatched.append(inputs))

    scanned, results, warnings = watcher.run_watch(token="tok", dry_run=False, max_dispatches=1, manifest=manifest)
    assert scanned == 4
    by_suffix = {r["suffix"]: r["action"] for r in results}
    assert by_suffix == {
        "cann9.3.0.20261210144800": "already-published",
        "cann9.3.0.20261211144800": "dispatched",
        "cann9.3.0.20261212144800": "deferred",
        "cann9.3.0.20261213144800": "partial-publication",
    }
    # Deferred target C must NOT waste an SWR HEAD request.
    assert swr_checked == [tag_b]
    assert len(dispatched) == 1
    assert dispatched[0]["build_image"] == f"{HK}:{tag_b}"
    assert any("partial publication" in w for w in warnings)
