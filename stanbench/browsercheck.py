"""Playwright smoke test of the actual generated report, with networking disabled."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .report import report_name


def check(site, report, diagnostics, executable=None, html_content=False):
    from playwright.sync_api import expect, sync_playwright

    site, report, diagnostics = Path(site), Path(report), Path(diagnostics)
    meta = json.loads((site / "data/metadata.json").read_text(encoding="utf-8"))
    overview = json.loads((site / "data/overview.json").read_text(encoding="utf-8"))
    models = overview["models"]
    groups = overview["groups"]
    cases = {r["case"] for r in groups}
    errors, requests, messages = [], [], []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=executable)
        context = browser.new_context(offline=True, accept_downloads=True, viewport={"width": 1440, "height": 960})
        page = context.new_page()
        page.set_default_timeout(15000)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: messages.append(f"{m.type}: {m.text}"))
        page.on("request", lambda r: requests.append(r.url) if r.url.startswith(("http://", "https://")) else None)
        context.route("http://**/*", lambda r: r.abort())
        context.route("https://**/*", lambda r: r.abort())
        try:
            if html_content:
                # Local restricted environments may block file:// navigation itself.
                # CI deliberately uses the default real file:// test, not this fallback.
                page.set_content(report.read_text(encoding="utf-8"))
            else:
                page.goto(report.resolve().as_uri())
            frame = page.frame_locator("#report-frame")
            expect(frame.locator("#run-info")).to_contain_text(str(meta["run_id"]), timeout=60000)
            expect(frame.locator("#matrix tbody tr")).to_have_count(len(cases))
            expect(frame.locator("#timings tbody tr")).to_have_count(min(200, len(groups)))
            for status in {r["status"] for r in groups}:
                frame.locator("#status").select_option(status)
                expect(frame.locator("#matrix tbody tr")).to_have_count(len({r["case"] for r in groups if r["status"] == status}))
            frame.locator("#status").select_option("")
            frame.locator("#search").fill("__no_such_model_123456__")
            expect(frame.locator("#matrix tbody tr")).to_have_count(0)
            frame.locator("#search").fill("")
            expect(frame.locator("#matrix tbody tr")).to_have_count(len(cases))
            if groups:
                engine = groups[0]["engine"]
                frame.locator("#engine").select_option(engine)
                expect(frame.locator("#matrix tbody tr")).to_have_count(len({r["case"] for r in groups if r["engine"] == engine}))
                frame.locator("#engine").select_option("")
                sort = frame.locator("#timings thead button").filter(has_text="Cold compile")
                sort.click()
                expect(sort).to_contain_text("↑")
                sort.click()
                expect(sort).to_contain_text("↓")
            if cases:
                selected = next(m for m in models if m["case"] in cases)
                frame.locator("#matrix .model-link").first.click()
                expect(frame.locator("#detail-title")).to_have_text(selected["case"])
                expect(frame.locator("#detail-content h3").first).to_have_text("Individual attempt")
                with page.expect_download() as downloaded:
                    frame.get_by_text("Download scalar statistics (CSV)").click()
                if downloaded.value.path().read_bytes() != (site / "data" / selected["csv"]).read_bytes():
                    raise AssertionError("Embedded scalar CSV differs from original")
                expect(frame.locator("#detail-content select")).to_be_visible()
                frame.locator("#close-detail").click()
            if (site / "data/results.csv").exists():
                with page.expect_download() as downloaded:
                    frame.locator("#downloads").get_by_text("results.csv", exact=True).click()
                if downloaded.value.path().read_bytes() != (site / "data/results.csv").read_bytes():
                    raise AssertionError("Embedded results CSV differs from original")
            page.get_by_role("button", name="Visualizations", exact=True).click()
            expect(frame.locator("#run-info")).to_contain_text(str(meta["run_id"]), timeout=60000)
            frame.locator("#quality").select_option("all")
            frame.locator("#phase").select_option("sample_s")
            if any(isinstance(r.get("sample_s"), (float, int)) and r["sample_s"] > 0 for r in groups):
                expect(frame.locator("#timing svg")).to_have_count(1)
            else:
                expect(frame.locator("#timing")).to_contain_text("No matching")
            if any(r["phase"] == "sample_s" and r["quality"] == "all" for r in overview.get("paired_speedups", [])):
                expect(frame.locator("#speedup svg")).to_have_count(1)
            if any(isinstance(r.get("max_mean_effect"), (int, float)) and isinstance(r.get("ess_bulk_min_per_s"), (int, float)) and r["ess_bulk_min_per_s"] > 0 for r in groups):
                expect(frame.locator("#efficiency svg")).to_have_count(1)
            if any(isinstance(r.get("rhat_max"), (int, float)) and isinstance(r.get("ess_bulk_min"), (int, float)) and r["ess_bulk_min"] > 0 for r in groups):
                expect(frame.locator("#convergence svg")).to_have_count(1)
            for model in models:
                detail = json.loads((site / "data" / model["detail"]).read_text(encoding="utf-8"))
                # Test one real usable forest plot; missing-only reports are allowed.
                usable = next((i for i, a in enumerate(detail["attempts"]) if any((v.get("ref_sd") or 0) > 0 and all(isinstance(v.get(k), (int, float)) for k in ("mean", "q05", "q95", "ref_mean", "ref_q05", "ref_q95")) for v in a["parameters"])), None)
                if usable is not None:
                    frame.locator("#model").select_option(model["case"])
                    expect(frame.locator("#attempt option")).to_have_count(len(detail["attempts"]))
                    frame.locator("#attempt").select_option(str(usable))
                    expect(frame.locator("#posterior svg")).to_have_count(1)
                    break
            page.get_by_role("button", name="Methodology", exact=True).click()
            expect(frame.locator("h1")).to_have_text("Benchmark methodology")
            page.get_by_role("button", name="Models", exact=True).click()
            expect(frame.locator("#matrix tbody tr")).to_have_count(len(cases))
            expect(page.locator("#report-error")).to_be_hidden()
            expect(frame.locator("#notice")).to_be_hidden()
            if errors or requests or any(x.startswith("error:") for x in messages):
                raise AssertionError(f"Browser errors={errors}; external requests={requests}; console={messages}")
            print(f"Offline browser validation passed: {len(cases)} cases, {len(groups)} groups")
        except Exception:
            diagnostics.mkdir(parents=True, exist_ok=True)
            (diagnostics / "browser.json").write_text(json.dumps({"errors": errors, "requests": requests, "console": messages}, indent=2), encoding="utf-8")
            try:
                page.screenshot(path=str(diagnostics / "failure.png"), full_page=True)
            except Exception as exc:
                print(f"Could not capture browser screenshot: {exc}")
            raise
        finally:
            browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--diagnostics", type=Path, default=Path("report-test"))
    parser.add_argument("--browser-executable")
    parser.add_argument("--html-content", action="store_true", help="Local fallback; CI tests actual file:// navigation")
    args = parser.parse_args()
    meta = json.loads((args.site / "data/metadata.json").read_text(encoding="utf-8"))
    check(args.site, args.report or args.site / report_name(meta), args.diagnostics, args.browser_executable, args.html_content)


if __name__ == "__main__":
    main()
