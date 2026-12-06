"""Persist dated offline snapshots in a dedicated Git branch before Pages deployment."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import shutil
import subprocess
from pathlib import Path

from .report import replace_once, report_name

BRANCH = "benchmark-archive"
MAX_SITE_BYTES = 950 * 1024**2  # leave headroom below the Pages 1 GB site limit


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_manifest(store):
    path = store / "manifest.json"
    if not path.exists():
        if store.exists() and any(store.iterdir()):
            raise ValueError("Archive exists without manifest; refusing to discard history")
        return {"schema": 1, "runs": []}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != 1 or not isinstance(manifest.get("runs"), list):
        raise ValueError("Unsupported archive manifest")
    seen = set()
    for row in manifest["runs"]:
        name = report_name(row)
        expected = f"{name[15:19]}/{name}"
        if row["path"] != expected or str(row["run_id"]) in seen:
            raise ValueError("Invalid or duplicated archive entry")
        seen.add(str(row["run_id"]))
        file = store / expected
        if not file.is_file() or file.is_symlink() or digest(file) != row["sha256"]:
            raise ValueError(f"Missing or damaged archived report: {expected}")
    return manifest


def render_index(manifest, path):
    rows = []
    for row in manifest["runs"]:
        fields = [row["started_at"], row["run_id"], row["attempt"], row["profile"], row["models"],
                  f"{row['received']}/{row['expected']}", row.get("status_counts", {}).get("pass", 0),
                  f"{row['bytes']/1024**2:.2f} MiB"]
        cells = "".join(f"<td>{html.escape(str(v))}</td>" for v in fields)
        href = html.escape(row["path"], quote=True)
        rows.append(f'<tr>{cells}<td><a href="{href}">Open report</a> | <a href="{href}" download>Download HTML</a></td></tr>')
    body = "\n".join(rows) or '<tr><td colspan="9">No published benchmark snapshots yet.</td></tr>'
    path.write_text(f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Stan benchmark archive</title><style>
body{{font:14px system-ui,sans-serif;background:#f4f6fa;color:#17243a;margin:0}}main{{max-width:1450px;margin:auto;padding:28px}}a{{color:#265cb8}}.scroll{{overflow-x:auto;background:white;border:1px solid #dce2eb;border-radius:8px}}table{{border-collapse:collapse;width:100%;text-align:left}}td,th{{padding:12px;border-bottom:1px solid #dce2eb;white-space:nowrap}}th{{background:#eef3fb}}p{{line-height:1.6}}
</style></head><body><main><p><a href="../index.html">Current benchmark</a> · <a href="manifest.json">Archive manifest (JSON)</a></p><h1>Benchmark archive</h1><p>Every snapshot contains its own results, D3 visualizations, provenance and downloadable tables. Save the HTML and open it offline in a current browser. Recovery replaces the snapshot for the original run; different run IDs remain separate.</p><div class="scroll"><table><thead><tr><th>Run start (UTC)</th><th>Run ID</th><th>Results through attempt</th><th>Profile</th><th>Models</th><th>Results</th><th>Passed</th><th>Size</th><th>Report</th></tr></thead><tbody>{body}</tbody></table></div></main></body></html>''', encoding="utf-8")


def merge_archive(site, store):
    """Prepare archive and live navigation. Smoke reports are not permanent entries."""
    site, store = Path(site), Path(store)
    meta = json.loads((site / "data/metadata.json").read_text(encoding="utf-8"))
    name = report_name(meta)
    source = site / name
    if not source.is_file():
        raise ValueError(f"Validated offline report missing: {source}")
    manifest = load_manifest(store)
    store.mkdir(parents=True, exist_ok=True)
    if meta["profile"] != "smoke":
        run = str(meta["run_id"])
        attempt = int(meta.get("artifact_collection", {}).get("attempt_cutoff", meta["run_attempt"]))
        previous = next((r for r in manifest["runs"] if str(r["run_id"]) == run), None)
        relative = f"{name[15:19]}/{name}"
        if previous and (previous["path"] != relative or int(previous["attempt"]) > attempt):
            raise ValueError("Refusing to overwrite an archive with an older attempt or a different original run date")
        target = store / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        row = {"run_id": run, "started_at": meta["started_at"], "finished_at": meta.get("finished_at"),
               "profile": meta["profile"], "attempt": attempt, "models": meta["models"], "received": meta["received"],
               "expected": meta["expected"], "status_counts": meta.get("status_counts", {}),
               "benchmark_sha": meta.get("benchmark_sha"), "path": relative, "bytes": target.stat().st_size, "sha256": digest(target)}
        manifest["runs"] = [r for r in manifest["runs"] if str(r["run_id"]) != run] + [row]
        manifest["runs"].sort(key=lambda r: (r["started_at"], int(r["run_id"])), reverse=True)
        report_href = f"archive/{relative}"
        source.unlink()  # do not duplicate the large report in Pages
    else:
        report_href = name
    (store / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    render_index(manifest, store / "index.html")
    live_archive = site / "archive"
    if live_archive.exists():
        shutil.rmtree(live_archive)
    shutil.copytree(store, live_archive)
    for file in ("index.html", "plots.html", "methodology.html"):
        p = site / file
        links = f'<a href="archive/index.html">Archive</a><a href="{report_href}" download>Offline HTML</a>'
        p.write_text(replace_once(p.read_text(encoding="utf-8"), "</nav>", links + "</nav>"), encoding="utf-8")
    size = sum(p.stat().st_size for p in site.rglob("*") if p.is_file())
    if size > MAX_SITE_BYTES:
        raise ValueError(f"Pages site would exceed archive safety budget ({size:,} bytes). Preserve existing archives and review storage before publishing.")
    return manifest


def git(repo, *args, capture=False):
    return subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(repo), *args], check=True, text=True, capture_output=capture).stdout


def prepare(site, repo, worktree):
    """Use checkout's scoped credentials; non-force push protects concurrent history."""
    repo, worktree = Path(repo).resolve(), Path(worktree).resolve()
    ref = f"refs/heads/{BRANCH}"
    remote = git(repo, "ls-remote", "--heads", "origin", ref, capture=True).strip()
    if remote:
        git(repo, "fetch", "--depth=1", "origin", ref)
        git(repo, "worktree", "add", "--detach", str(worktree), "FETCH_HEAD")
    else:
        git(repo, "worktree", "add", "--detach", str(worktree), "HEAD")
        git(worktree, "switch", "--orphan", BRANCH)
    try:
        manifest = merge_archive(site, worktree / "archive")
        git(worktree, "add", "-A", "--", "archive")
        if git(worktree, "status", "--porcelain", capture=True).strip():
            git(worktree, "-c", "user.name=github-actions[bot]", "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com", "commit", "-m", "Update dated benchmark report archive")
            git(worktree, "push", "origin", f"HEAD:{ref}")  # never force; fail safely on concurrent external writes
        print(f"Persistent archive contains {len(manifest['runs'])} run snapshots")
    finally:
        git(repo, "worktree", "remove", "--force", str(worktree))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--worktree", type=Path, required=True)
    args = p.parse_args()
    prepare(args.site, args.repo, args.worktree)


if __name__ == "__main__":
    main()
