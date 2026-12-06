"""Offline report and persistent archive regression tests (no native Stan build)."""
import base64
import gzip
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from stanbench.archive import BRANCH, load_manifest, merge_archive, prepare
from stanbench.common import write_json
from stanbench.report import build, report_name

ROOT = Path(__file__).resolve().parents[1]


def make_site(path, run="1001", attempt=1, profile="full", date="2026-12-06"):
    shutil.copytree(ROOT / "docs", path, ignore=shutil.ignore_patterns("data", "archive"))
    vendor = path / "assets/vendor"
    vendor.mkdir(exist_ok=True)
    if not (vendor / "d3.min.js").exists():
        # Pure Python tests check bundling; the opt-in browser test requires real D3.
        (vendor / "d3.min.js").write_text("/* test placeholder */", encoding="utf-8")
        (vendor / "D3-LICENSE").write_text("test placeholder", encoding="utf-8")
    data = path / "data"
    meta = {"run_id": run, "run_attempt": 1, "started_at": f"{date}T10:00:00+00:00", "profile": profile,
            "artifact_collection": {"attempt_cutoff": attempt}, "models": 2, "expected": 6, "received": 4,
            "status_counts": {"pass": 3, "compile_error": 1, "missing": 2}, "engines": ["cmdstan", "pystan2", "httpstan"],
            "runners": ["ubuntu-24.04"], "sources": {}, "jobs": [], "thresholds": {"rhat": 1.01, "ess": 400, "mean_effect": 0.1}, "paired": True}
    groups, models = [], []
    for i, case in enumerate(("fixture-passed", "fixture-failed")):
        details = []
        for j, engine in enumerate(meta["engines"]):
            status = "pass" if i == 0 else ("compile_error" if j == 0 else "missing")
            row = {"case": case, "engine": engine, "runner": "ubuntu-24.04", "status": status,
                   "compiled": int(status == "pass"), "sampled": int(status == "pass"), "attempts": 1, "reason": "Fixture",
                   "compile_s": 1.0 + j if i == 0 else None, "sample_s": 0.5 + j if i == 0 else None,
                   "max_mean_effect": 0.02 if i == 0 else None, "ess_bulk_min_per_s": 500 if i == 0 else None,
                   "rhat_max": 1.005 if i == 0 else None, "ess_bulk_min": 800 if i == 0 else None}
            groups.append(row)
            parameter = {"parameter": "theta", "mean": 0.01, "ref_mean": 0.0, "sd": 1.0, "ref_sd": 1.0,
                         "q05": -1.6, "q95": 1.7, "ref_q05": -1.65, "ref_q95": 1.65,
                         "mean_effect": 0.01, "issues": []}
            details.append({"result": {**row, "repeat": 1, "compile_status": "pass" if i == 0 else "fail", "sampling_status": "pass" if i == 0 else "not_run"}, "parameters": [parameter] if i == 0 else []})
        models.append({"case": case, "reference": case, "detail": f"cases/{case}.json", "csv": f"cases/{case}.csv"})
        write_json(data / models[-1]["detail"], {"attempts": details, "peers": []})
        (data / models[-1]["csv"]).write_text("parameter,mean\ntheta,0.01\n", encoding="utf-8")
    write_json(data / "metadata.json", meta)
    write_json(data / "overview.json", {"models": models, "groups": groups, "paired_speedups": [{"case": "fixture-passed", "runner": "ubuntu-24.04", "engine": "pystan2", "phase": "sample_s", "quality": "all", "speedup": 0.5, "pairs": 1, "runner_session_id": "fixture", "min_speedup": 0.5, "max_speedup": 0.5}]})
    (data / "results.csv").write_bytes(b'case,status\nfixture-passed,pass\nfixture-failed,compile_error\n')
    # The bundle must not interpret data values as HTML or scripts.
    (data / "summary.md").write_text("</script><script>throw Error('must remain data')</script>", encoding="utf-8")
    return path, meta


def test_offline_bundle_preserves_original_files(tmp_path):
    site, meta = make_site(tmp_path / "site")
    report = build(site)
    assert report.name == "stan-benchmark-2026-12-06-run-1001.html"
    text = report.read_text(encoding="utf-8")
    payload = text.split('id="report-bundle">', 1)[1].split("</script>", 1)[0]
    bundle = json.loads(payload)
    for key, value in bundle["files"].items():
        assert gzip.decompress(base64.b64decode(value)) == (site / key).read_bytes()
    assert set(bundle["pages"]) == {"index.html", "plots.html", "methodology.html"}
    assert all('src="assets/' not in html for html in bundle["pages"].values())
    assert build(site).read_bytes() == text.encode("utf-8")
    assert report_name({**meta, "started_at": "2026-12-07T01:00:00+02:00"}) == report.name
    with pytest.raises(ValueError, match="run ID"):
        report_name({**meta, "run_id": "../unsafe"})


def test_archive_preserves_history_and_replaces_only_same_run(tmp_path):
    store = tmp_path / "store"
    a, _ = make_site(tmp_path / "first")
    build(a)
    first = merge_archive(a, store)["runs"][0]
    b, _ = make_site(tmp_path / "second", run="1002", date="2026-12-07")
    build(b)
    manifest = merge_archive(b, store)
    assert [r["run_id"] for r in manifest["runs"]] == ["1002", "1001"]
    assert (b / "archive" / first["path"]).is_file()
    assert "archive/index.html" in (b / "index.html").read_text(encoding="utf-8")
    assert not list(b.glob("stan-benchmark-*.html"))
    repair, _ = make_site(tmp_path / "repair", attempt=2)
    build(repair)
    manifest = merge_archive(repair, store)
    assert len(manifest["runs"]) == 2
    repaired = next(r for r in manifest["runs"] if r["run_id"] == "1001")
    assert repaired["attempt"] == 2 and repaired["path"] == first["path"] and repaired["sha256"] != first["sha256"]
    old, _ = make_site(tmp_path / "old")
    build(old)
    with pytest.raises(ValueError, match="older attempt"):
        merge_archive(old, store)
    smoke, _ = make_site(tmp_path / "smoke", run="1003", profile="smoke")
    smoke_report = build(smoke)
    assert len(merge_archive(smoke, store)["runs"]) == 2
    assert smoke_report.is_file()
    (store / repaired["path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="damaged"):
        load_manifest(store)


def test_archive_git_branch(tmp_path):
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    subprocess.run(["git", "init", "-b", "main", str(repo)], check=True, capture_output=True)
    (repo / "original.txt").write_text("Do not modify main", encoding="utf-8")
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    git("add", "original.txt")
    git("-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-m", "initial")
    git("remote", "add", "origin", str(remote))
    git("push", "origin", "main")
    baseline = git("rev-parse", "HEAD")
    for run in ("2001", "2002"):
        site, _ = make_site(tmp_path / run, run=run)
        build(site)
        prepare(site, repo, tmp_path / "archive-store")
    assert git("rev-parse", "HEAD") == baseline
    assert git("status", "--porcelain") == ""
    git("fetch", "origin", BRANCH)
    manifest = json.loads(git("show", "FETCH_HEAD:archive/manifest.json"))
    assert {r["run_id"] for r in manifest["runs"]} == {"2001", "2002"}
    assert "original.txt" not in git("ls-tree", "--name-only", "FETCH_HEAD")


@pytest.mark.skipif(os.environ.get("STANBENCH_TEST_BROWSER") != "1", reason="Linux CI installs Playwright and D3 for real offline browser test")
def test_offline_browser(tmp_path):
    from stanbench.browsercheck import check
    site, _ = make_site(tmp_path / "browser")
    assert (site / "assets/vendor/d3.min.js").stat().st_size > 10000, "Run npm install and npm run vendor first"
    check(site, build(site), ROOT / "report-test", executable=os.environ.get("STANBENCH_BROWSER_EXECUTABLE"), html_content=os.environ.get("STANBENCH_BROWSER_HTML_CONTENT") == "1")
