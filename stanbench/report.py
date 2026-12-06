"""Generate a single-file, offline copy of the actual D3 results website."""
from __future__ import annotations

import argparse
import base64
import gzip
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = {"index.html": "overview.js", "plots.html": "plots.js", "methodology.html": None}
MAX_REPORT_BYTES = 90 * 1024**2  # below GitHub's 100 MiB per-file limit


def report_name(meta):
    run = str(meta["run_id"])
    if not re.fullmatch(r"[0-9]+", run):
        raise ValueError(f"Invalid source run ID: {run!r}")
    date = datetime.fromisoformat(meta["started_at"].replace("Z", "+00:00"))
    if date.tzinfo is None:
        raise ValueError("Report start time must include a timezone")
    return f"stan-benchmark-{date.astimezone(timezone.utc):%Y-%m-%d}-run-{run}.html"


def safe_json(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def inline_script(source):
    if re.search(r"</script", source, re.I):
        raise ValueError("Unsafe literal closing script tag in JavaScript source")
    return f"<script>{source}</script>"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one offline template marker: {old}")
    return source.replace(old, new, 1)


def bundle_pages(site):
    assets = site / "assets"
    css = (assets / "style.css").read_text(encoding="utf-8")
    if re.search(r"</style|@import|url\s*\(", css, re.I):
        raise ValueError("CSS requires explicit offline resource handling")
    common = re.sub(r"^export ", "", (assets / "common.js").read_text(encoding="utf-8"), flags=re.M)
    bridge = (ROOT / "scripts/offline-frame.js").read_text(encoding="utf-8")
    d3 = (assets / "vendor/d3.min.js").read_text(encoding="utf-8")
    # Preserve the locally vendored D3 license in the generated report itself.
    license_text = (assets / "vendor/D3-LICENSE").read_text(encoding="utf-8")
    pages = {}
    for name, script in PAGES.items():
        page = (site / name).read_text(encoding="utf-8")
        page = replace_once(page, '<link rel="stylesheet" href="assets/style.css">', f"<style>{css}</style>")
        page, count = re.subn(r"<header\b[^>]*>.*?</header>", "", page, count=1, flags=re.S | re.I)
        if count != 1:
            raise ValueError(f"Missing page header: {name}")
        code = bridge
        if script:
            page = replace_once(page, f'<script type="module" src="assets/{script}"></script>', "")
            source, count = re.subn(r"^import .*? from ['\"]\./common\.js['\"];\s*", "", (assets / script).read_text(encoding="utf-8"), count=1, flags=re.M)
            if count != 1:
                raise ValueError(f"Unexpected module imports: {script}")
            code += "\n(() => {\n" + common + "\n" + source + "\n})();"
        if name == "plots.html":
            page = replace_once(page, '<script defer src="assets/vendor/d3.min.js"></script>', "")
            page = replace_once(page, "</head>", inline_script(d3) + "</head>")
        # Any newly added external script or stylesheet must be handled deliberately.
        if re.search(r"<(?:script|img|iframe)\b[^>]*\bsrc\s*=|<link\b[^>]*\bhref\s*=", page, re.I):
            raise ValueError(f"Unbundled resource in {name}")
        pages[name] = replace_once(page, "</body>", inline_script(code) + "</body>")
    return css, pages, license_text


def build(site, output=None):
    site = Path(site)
    meta = json.loads((site / "data/metadata.json").read_text(encoding="utf-8"))
    filename = report_name(meta)
    css, pages, d3_license = bundle_pages(site)
    data = {}
    for path in sorted((site / "data").rglob("*")):
        if path.is_file() and path.suffix in {".json", ".csv", ".md"}:
            if path.is_symlink():
                raise ValueError(f"Unexpected symlink in report data: {path}")
            data[path.relative_to(site).as_posix()] = base64.b64encode(gzip.compress(path.read_bytes(), compresslevel=6, mtime=0)).decode("ascii")
    if not {"data/metadata.json", "data/overview.json"} <= data.keys():
        raise ValueError("Missing report metadata or overview")
    runtime = (ROOT / "scripts/offline-runtime.js").read_text(encoding="utf-8")
    bundle = safe_json({"pages": pages, "files": data, "d3_license": d3_license})
    title = html.escape(f"Stan benchmark | {meta['profile']} | run {meta['run_id']}")
    report = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>{css}
body{{height:100vh;height:100dvh;display:flex;flex-direction:column;overflow:hidden}}
#frame-host{{flex:1;min-height:0}} #report-frame{{width:100%;height:100%;border:0}}
.offline-nav{{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:9px 16px}}
.offline-nav button{{color:white;background:transparent;border:1px solid #71819a;padding:8px 12px;border-radius:6px;cursor:pointer}}
.offline-nav button[aria-current]{{background:#265cb8}} .offline-label{{color:#d4deed;font-size:12px;margin-left:auto}}
</style></head><body><header><nav class="offline-nav" aria-label="Report pages"><span class="brand">Stan Posterior Benchmark</span>
<button data-page="index.html">Models</button><button data-page="plots.html">Visualizations</button><button data-page="methodology.html">Methodology</button><span class="offline-label">Offline report · {html.escape(str(meta['run_id']))}</span></nav></header>
<div id="report-error" class="notice" role="alert" hidden></div><div id="frame-host"></div>
<noscript>This interactive report requires JavaScript. No internet connection is needed.</noscript>
<script type="application/json" id="report-bundle">{bundle}</script>{inline_script(runtime)}</body></html>'''
    encoded = report.encode("utf-8")
    if len(encoded) > MAX_REPORT_BYTES:
        raise ValueError(f"Offline report exceeds {MAX_REPORT_BYTES} bytes; retain numerical artifacts and reduce report size before publishing")
    destination = Path(output) if output else site / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(encoded)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = build(args.site, args.output)
    print(f"Offline report: {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
