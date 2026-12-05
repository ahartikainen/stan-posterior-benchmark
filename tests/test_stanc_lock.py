"""Check compiler lock reproducibility without native toolchains or network."""
from copy import deepcopy
import hashlib
from pathlib import Path

import pytest
import yaml

from stanbench import stanc_lock
from stanbench.common import read_json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fake_release(monkeypatch):
    blobs = {name: f"fake compiler {name}".encode() for name in stanc_lock.ASSETS.values()}
    snapshot = {
        "repository": stanc_lock.REPOSITORY, "tag": "nightly", "release_id": 42,
        "target_commitish": "main", "published_at": "2026-12-01T00:00:00Z",
        "assets": {name: {"id": i, "size": len(blob), "digest": "sha256:" + hashlib.sha256(blob).hexdigest(),
                          "updated_at": "2026-12-01T00:00:00Z"}
                   for i, (name, blob) in enumerate(blobs.items(), 1)},
    }
    monkeypatch.setattr(stanc_lock, "release_snapshot", lambda tag: deepcopy(snapshot))
    monkeypatch.setattr(stanc_lock, "download_asset", lambda tag, name, path: path.write_bytes(blobs[name]))
    return snapshot, blobs


def test_frozen_release_is_used_by_all_three_native_builds(tmp_path, fake_release, monkeypatch):
    _, blobs = fake_release
    lock = stanc_lock.lock_release("nightly", tmp_path)
    plan = {"cmdstan_stanc": lock}
    assert lock["tag"] == "nightly"
    # Native setup and retries need no access to the release tag after planning.
    def no_network(*args):
        pytest.fail("A runner attempted to download stanc3 again")
    monkeypatch.setattr(stanc_lock, "release_snapshot", no_network)
    monkeypatch.setattr(stanc_lock, "download_asset", no_network)
    for system, name in stanc_lock.ASSETS.items():
        source = tmp_path / system
        tag, asset = stanc_lock.install_locked_stanc(plan, tmp_path, source, system=system)
        assert tag == "nightly" and asset["sha256"] == hashlib.sha256(blobs[name]).hexdigest()
        assert (source / "bin" / name).read_bytes() == blobs[name]
        native = (source / "build/windows/downloads/stanc-nightly.exe" if system == "Windows"
                  else source / "bin/stanc")
        assert native.read_bytes() == blobs[name]
        stanc_lock.verify_asset(native, asset)
        # Same bytes on a fresh machine during a rerun.
        stanc_lock.install_locked_stanc(plan, tmp_path, tmp_path / (system + "-retry"), system=system)
    path = tmp_path / stanc_lock.BUNDLE / "linux-stanc"
    path.write_bytes(b"!" * len(blobs["linux-stanc"]))
    with pytest.raises(RuntimeError, match="missing or corrupt"):
        stanc_lock.install_locked_stanc(plan, tmp_path, tmp_path / "bad", system="Linux")
    assert not (tmp_path / "bad").exists()


def test_moving_nightly_fails_before_publishing_plan(tmp_path, fake_release, monkeypatch):
    snapshot, _ = fake_release
    changed = deepcopy(snapshot)
    changed["assets"]["windows-stanc"]["id"] += 100
    responses = iter([snapshot, changed])
    monkeypatch.setattr(stanc_lock, "release_snapshot", lambda tag: next(responses))
    with pytest.raises(RuntimeError, match="changed while locking"):
        stanc_lock.lock_release("nightly", tmp_path)
    assert not (tmp_path / stanc_lock.BUNDLE).exists()
    assert not list(tmp_path.iterdir())


def test_upstream_digest_mismatch_fails_before_publishing_plan(tmp_path, fake_release, monkeypatch):
    _, blobs = fake_release
    blobs["windows-stanc"] = b"!" * len(blobs["windows-stanc"])
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        stanc_lock.lock_release("nightly", tmp_path)
    assert not (tmp_path / stanc_lock.BUNDLE).exists()


def test_ci_and_plan_include_the_locked_compiler_bundle():
    config = read_json(ROOT / "config.json")
    assert config["cmdstan_stanc_tag"] == "nightly"
    assert "windows-2022" in config["runners"] and "windows-2025" not in config["runners"]
    workflows = ROOT / ".github/workflows"
    benchmark = yaml.safe_load((workflows / "benchmark.yml").read_text(encoding="utf-8"))
    upload = next(s for s in benchmark["jobs"]["plan"]["steps"] if s.get("id") == "upload")
    assert set(upload["with"]["path"].split()) == {"work/plan.json", "work/cmdstan-stanc/"}
    ci = yaml.safe_load((workflows / "ci.yml").read_text(encoding="utf-8"))
    assert "windows-2022" in ci["jobs"]["tests"]["strategy"]["matrix"]["os"]
    preflight = yaml.safe_load((workflows / "preflight.yml").read_text(encoding="utf-8"))
    for steps in (preflight["jobs"]["native"]["steps"], benchmark["jobs"]["benchmark"]["steps"]):
        activation = next(s for s in steps if s.get("uses") == "ilammy/msvc-dev-cmd@v1")
        assert str(activation["with"]["vsversion"]) == "2022"
