#!/usr/bin/env python3
"""L1 unit tests for build/publish_obs.py (no network, no OBS SDK)."""

import hashlib
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
sys.path.insert(0, str(REPO_ROOT / "build"))

import publish_obs  # noqa: E402


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("deep_gemm_ascend-0.1.6+gfd5d22d.cann9.3.0.20261203200000-cp312-cp312-manylinux_2_35_aarch64.whl", "deep-gemm-ascend"),
        ("deep_ep_ascend-1.1.0+ga161447.cann9.3.0.20261203200000-cp312-cp312-manylinux_2_35_aarch64.whl", "deep-ep-ascend"),
        ("deep_select_ascend-1.0.0+gbfa4507.cann9.3.0.20261203200000-cp312-cp312-manylinux_2_35_aarch64.whl", "deep-select-ascend"),
        ("flash_mla_ascend-0.1.0+gbfba1fd.cann9.3.0.20261203200000-py3-none-manylinux_2_35_aarch64.whl", "flash-mla-ascend"),
        ("tile_kernels-2.2.0+g370fc7f.cann9.3.0.20261203200000-py3-none-any.whl", "tile-kernels"),
        ("deep_jit_cache_a5-26.12.0+cann9.3.0.20261203200000.tl0115-py3-none-manylinux_2_35_aarch64.whl", "deep-jit-cache-a5"),
    ],
)
def test_canonical_project(filename: str, expected: str) -> None:
    assert publish_obs.canonical_project(Path(filename)) == expected


def test_object_key_uses_root_level_package_dir() -> None:
    key = publish_obs.object_key(
        "pypi/packages/ascend/repos/pypi",
        "deep-gemm-ascend",
        "deep_gemm_ascend-0.1.6+gfd5d22d.cann9.3.0.20261203200000-cp312-cp312-manylinux_2_35_aarch64.whl",
    )
    assert key == (
        "pypi/packages/ascend/repos/pypi/deep-gemm-ascend/"
        "deep_gemm_ascend-0.1.6+gfd5d22d.cann9.3.0.20261203200000-cp312-cp312-manylinux_2_35_aarch64.whl"
    )


def test_load_sha256sums(tmp_path: Path) -> None:
    (tmp_path / "SHA256SUMS").write_text(
        "abc123  one.whl\n"
        "def456 *two.whl\n"
        "invalid-line\n",
        encoding="utf-8",
    )
    assert publish_obs.load_sha256sums(tmp_path) == {"one.whl": "abc123", "two.whl": "def456"}


def test_sha256_file(tmp_path: Path) -> None:
    blob = tmp_path / "blob.bin"
    blob.write_bytes(b"deep-build")
    assert publish_obs.sha256_file(blob) == hashlib.sha256(b"deep-build").hexdigest()


def test_collect_wheels_accepts_matching_sha256sums(tmp_path: Path) -> None:
    wheel = tmp_path / "deep_gemm_ascend-0.1.6+gfd5d22d.cann9.3.0.20261203200000-cp312-cp312-manylinux_2_35_aarch64.whl"
    wheel.write_bytes(b"wheel")
    digest = hashlib.sha256(b"wheel").hexdigest()
    (tmp_path / "SHA256SUMS").write_text(f"{digest}  {wheel.name}\n", encoding="utf-8")
    assert publish_obs.collect_wheels(tmp_path) == [(wheel, "deep-gemm-ascend", digest)]


def test_collect_wheels_rejects_sha256_mismatch(tmp_path: Path) -> None:
    wheel = tmp_path / "deep_gemm_ascend-0.1.6+gfd5d22d.cann9.3.0.20261203200000-cp312-cp312-manylinux_2_35_aarch64.whl"
    wheel.write_bytes(b"wheel")
    (tmp_path / "SHA256SUMS").write_text(f"{'0' * 64}  {wheel.name}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="SHA256 mismatch"):
        publish_obs.collect_wheels(tmp_path)


def test_collect_wheels_rejects_wheel_missing_from_sha256sums(tmp_path: Path) -> None:
    wheel = tmp_path / "deep_gemm_ascend-0.1.6+gfd5d22d.cann9.3.0.20261203200000-cp312-cp312-manylinux_2_35_aarch64.whl"
    wheel.write_bytes(b"wheel")
    (tmp_path / "SHA256SUMS").write_text(f"{'0' * 64}  other.whl\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="missing from SHA256SUMS"):
        publish_obs.collect_wheels(tmp_path)


def test_collect_wheels_requires_at_least_one_wheel(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="No wheels found"):
        publish_obs.collect_wheels(tmp_path)


def test_dry_run_cli_does_not_require_obs_sdk(monkeypatch, tmp_path: Path, capsys) -> None:
    wheel = tmp_path / "tile_kernels-2.2.0+g370fc7f.cann9.3.0.20261203200000-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    monkeypatch.setattr(sys, "argv", ["publish_obs.py", "--dist", str(tmp_path), "--dry-run"])
    assert publish_obs.main() == 0
    out = capsys.readouterr().out
    assert "tile-kernels/tile_kernels-2.2.0+g370fc7f.cann9.3.0.20261203200000-py3-none-any.whl" in out


def test_workflow_publishes_from_a_branch_dispatch_when_opted_in() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    # A manual dispatch must be able to publish from any ref when the user ticks
    # publish_obs; release-tag refs publish unconditionally.
    assert "(github.event_name == 'workflow_dispatch' && inputs.publish_obs)" in workflow
    assert "startsWith(github.ref, 'refs/tags/public-release-')" in workflow
    # The old gate required a release-tag ref even for manual dispatches, so
    # publish_obs was silently ignored on a branch dispatch.
    assert (
        "startsWith(github.ref, 'refs/tags/public-release-') && "
        "(github.event_name == 'push' || inputs.publish_obs)"
    ) not in workflow


def test_workflow_names_artifact_and_run_from_the_cann_image() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    # The artifact name tracks the parsed image suffix; publish-obs downloads
    # the same artifact through the build job's output.
    assert 'echo "name=deep-build-a5-${DEEP_CANN_SUFFIX}" >> "$GITHUB_OUTPUT"' in workflow
    assert "artifact_name: ${{ steps.artifact.outputs.name }}" in workflow
    assert (
        "          name: ${{ steps.artifact.outputs.name }}\n"
        "          path: dist/release/*"
    ) in workflow
    assert (
        "          name: ${{ needs.l2-l3-cpu-build.outputs.artifact_name }}\n"
        "          path: dist/release"
    ) in workflow
    assert "name: deep-build-a5-cann\n" not in workflow
    # Run titles show the dispatched image so different CANN baselines are easy
    # to tell apart in the Actions list.
    assert (
        "run-name: ${{ inputs.build_image || 'SWR CANN 9.3.0 nightly' }} · ${{ github.ref_name }}"
        in workflow
    )


def test_env_or_treats_empty_string_as_unset(monkeypatch) -> None:
    monkeypatch.setenv("OBS_BUCKET", "")
    assert publish_obs.env_or("OBS_BUCKET", "fallback") == "fallback"
    monkeypatch.setenv("OBS_BUCKET", "  custom  ")
    assert publish_obs.env_or("OBS_BUCKET", "fallback") == "custom"
    monkeypatch.delenv("OBS_BUCKET")
    assert publish_obs.env_or("OBS_BUCKET", "fallback") == "fallback"


def _fake_head(*headers: tuple[str, str]):
    """Mimic esdk-obs GetResult: only ``header`` carries size/metadata."""
    from types import SimpleNamespace

    return SimpleNamespace(status=200, header=list(headers))


def test_remote_size_and_sha256_come_from_raw_headers() -> None:
    head = _fake_head(("content-length", "321"), ("x-obs-meta-sha256", "ABCDEF"))
    assert publish_obs.remote_size(head) == 321
    assert publish_obs.remote_sha256(head) == "abcdef"


    # esdk-obs-python strips the x-obs-meta- prefix and exposes user metadata directly as "sha256".
    stripped = types.SimpleNamespace(header=[("content-length", "99"), ("sha256", "DEADBEEF")])
    assert publish_obs.remote_sha256(stripped) == "deadbeef"


def test_remote_size_ignores_missing_or_bad_length() -> None:
    assert publish_obs.remote_size(_fake_head()) is None
    assert publish_obs.remote_size(_fake_head(("content-length", "not-a-number"))) is None


def test_existing_object_action_skips_identical_sha256() -> None:
    head = _fake_head(("content-length", "321"), ("x-obs-meta-sha256", "abc"))
    assert publish_obs.existing_object_action(head, 321, "abc", overwrite=False) == "skip"


def test_existing_object_action_rejects_different_sha256() -> None:
    head = _fake_head(("content-length", "321"), ("x-obs-meta-sha256", "abc"))
    with pytest.raises(SystemExit, match="different sha256"):
        publish_obs.existing_object_action(head, 321, "def", overwrite=False)


def test_existing_object_action_rejects_different_size() -> None:
    head = _fake_head(("content-length", "999"), ("x-obs-meta-sha256", "abc"))
    with pytest.raises(SystemExit, match="different size"):
        publish_obs.existing_object_action(head, 321, "abc", overwrite=False)


def test_existing_object_action_rejects_unverifiable_object() -> None:
    head = _fake_head(("content-length", "321"))
    with pytest.raises(SystemExit, match="cannot be verified"):
        publish_obs.existing_object_action(head, 321, "abc", overwrite=False)


def test_existing_object_action_overwrite_always_uploads() -> None:
    head = _fake_head(("content-length", "1"), ("x-obs-meta-sha256", "abc"))
    assert publish_obs.existing_object_action(head, 321, "def", overwrite=True) == "upload"


def _install_fake_obs(monkeypatch, dist: Path, *, put_status: int = 200, put_error: str = "") -> dict:
    """Replace the lazily imported OBS SDK with a recording fake."""
    import types

    calls: dict[str, object] = {}

    class FakeClient:
        def __init__(self, **kwargs):
            calls["init"] = kwargs

        def headObject(self, bucket, key):
            return types.SimpleNamespace(status=404, header=[])

        def putFile(self, *args, **kwargs):
            calls["args"] = args
            calls["kwargs"] = kwargs
            return types.SimpleNamespace(status=put_status, errorMessage=put_error)

        def close(self):
            calls["closed"] = True

    fake_obs = types.ModuleType("obs")
    fake_obs.ObsClient = FakeClient
    monkeypatch.setitem(sys.modules, "obs", fake_obs)
    monkeypatch.setenv("OBS_ACCESS_KEY_ID", "ak")
    monkeypatch.setenv("OBS_SECRET_ACCESS_KEY", "sk")
    for name in ("OBS_BUCKET", "OBS_ENDPOINT", "OBS_PYPI_PREFIX"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "argv", ["publish_obs.py", "--dist", str(dist)])
    return calls


def test_put_file_uses_the_sdk_single_request_signature(monkeypatch, tmp_path: Path) -> None:
    wheel = tmp_path / "deep_gemm_ascend-0.1.6+gfd5d22d.cann9.3.0.beta.2-cp312-cp312-manylinux_2_35_aarch64.whl"
    wheel.write_bytes(b"wheel")
    calls = _install_fake_obs(monkeypatch, tmp_path)

    assert publish_obs.main() == 0
    assert calls["args"] == (
        publish_obs.DEFAULT_BUCKET,
        f"pypi/packages/ascend/repos/pypi/deep-gemm-ascend/{wheel.name}",
        str(wheel),
    )
    kwargs = calls["kwargs"]
    assert kwargs["metadata"]["sha256"] == hashlib.sha256(b"wheel").hexdigest()
    # The Python SDK's putFile has no partSize/taskNum parameters; passing them
    # raises TypeError before the upload starts.
    assert "partSize" not in kwargs
    assert "taskNum" not in kwargs
    assert calls["closed"] is True


def test_put_file_failure_raises(monkeypatch, tmp_path: Path) -> None:
    wheel = tmp_path / "tile_kernels-2.2.0+g370fc7f.cann9.3.0.beta.2-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    _install_fake_obs(monkeypatch, tmp_path, put_status=500, put_error="boom")

    with pytest.raises(SystemExit, match="Upload failed"):
        publish_obs.main()


def test_object_exists_only_treats_404_as_absent() -> None:
    class FakeClient:
        def __init__(self, status=None, exc=None):
            self.status = status
            self.exc = exc

        def headObject(self, bucket, key):
            if self.exc is not None:
                raise self.exc
            return types.SimpleNamespace(status=self.status, errorMessage="err")

    exists, head = publish_obs.object_exists(FakeClient(status=200), "b", "k")
    assert exists is True and head is not None

    exists, head = publish_obs.object_exists(FakeClient(status=404), "b", "k")
    assert exists is False and head is None

    for bad_status in (403, 500, 503):
        with pytest.raises(SystemExit, match=f"HTTP {bad_status}"):
            publish_obs.object_exists(FakeClient(status=bad_status), "b", "k")

    with pytest.raises(SystemExit, match="HEAD failed"):
        publish_obs.object_exists(FakeClient(exc=TimeoutError("timed out")), "b", "k")
