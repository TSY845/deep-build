#!/usr/bin/env python3
"""L1 unit tests for build/install_deps.py (no network, no torch import)."""

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "build"))

import install_deps  # noqa: E402


def _manifest(tmp_path: Path, **target) -> Path:
    base = {
        "cann": "9.3.0",
        "python": "3.12",
        "torch": "2.13.0",
        "torch_npu": "2.13.0.post1",
        "tilelang": "0.1.15",
    }
    base.update(target)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"target": base}), encoding="utf-8")
    return path


def test_requirements_follow_manifest_pins(tmp_path: Path) -> None:
    manifest = json.loads(_manifest(tmp_path).read_text(encoding="utf-8"))
    assert install_deps.requirements(manifest) == [
        "torch==2.13.0",
        "torch-npu===2.13.0.post1",
        "tilelang==0.1.15",
    ]


def test_requirements_track_changed_pins(tmp_path: Path) -> None:
    path = _manifest(tmp_path, torch="2.13.1", torch_npu="2.13.1.post2")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert install_deps.requirements(manifest) == [
        "torch==2.13.1",
        "torch-npu===2.13.1.post2",
        "tilelang==0.1.15",
    ]


def test_requirements_require_torch_npu_pin(tmp_path: Path) -> None:
    manifest = json.loads(_manifest(tmp_path).read_text(encoding="utf-8"))
    del manifest["target"]["torch_npu"]
    with pytest.raises(KeyError):
        install_deps.requirements(manifest)


def test_pip_command_uses_both_indexes_and_tools() -> None:
    command = install_deps.pip_command(["torch==2.13.0"])
    joined = " ".join(command)
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in joined
    assert "--extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly" in joined
    assert "torch==2.13.0" in command
    assert "auditwheel==6.8.2" in command
    assert "patchelf" in command
    assert "tree-sitter==0.25.2" in command
    assert "tree-sitter-cpp==0.23.4" in command


def test_dry_run_prints_command_without_installing(tmp_path: Path, monkeypatch, capsys) -> None:
    path = _manifest(tmp_path)

    def _fail(*args, **kwargs):  # pragma: no cover - must never run
        raise AssertionError("dry-run must not invoke pip")

    monkeypatch.setattr(install_deps.subprocess, "run", _fail)
    monkeypatch.setattr(
        sys, "argv", ["install_deps.py", "--manifest", str(path), "--dry-run"]
    )

    assert install_deps.main() == 0
    out = capsys.readouterr().out
    assert "torch==2.13.0" in out
    assert "torch-npu===2.13.0.post1" in out
    assert "tilelang==0.1.15" in out


def test_repo_manifest_exposes_all_pins() -> None:
    manifest = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))
    reqs = install_deps.requirements(manifest)
    assert reqs == [
        f"torch=={manifest['target']['torch']}",
        f"torch-npu==={manifest['target']['torch_npu']}",
        f"tilelang=={manifest['target']['tilelang']}",
    ]
    assert manifest["target"]["torch_npu"].startswith(manifest["target"]["torch"])
