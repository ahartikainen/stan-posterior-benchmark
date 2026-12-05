"""One model in a fresh process. Stage checkpoints survive a crash/timeout."""
from __future__ import annotations

import argparse
import os
import time
import traceback
from pathlib import Path

from .catalog import load_case, load_reference
from .common import read_json, utc, write_json


def isolate_httpstan_cache():
    """Redirect only httpstan's appdirs cache, including in spawned multiprocessing children."""
    target = os.environ.get("BENCH_HTTPSTAN_CACHE")
    if not target:
        return
    import appdirs
    original = appdirs.user_cache_dir
    if getattr(original, "_stanbench", False):
        return
    def cache(appname=None, *args, **kwargs):
        if appname == "httpstan":
            return target
        return original(appname, *args, **kwargs)
    cache._stanbench = True
    appdirs.user_cache_dir = cache


# multiprocessing's spawn imports this module as __mp_main__ on Windows.
# A sitecustomize module is installed for spawn variants that do not import the original main.
def execute(task, plan, engine, db, folder, result_path):
    from .engines import ENGINES

    started = time.perf_counter()
    r = {"case": task["case"], "model": task["model"], "dataset": task["dataset"],
         "reference": task["reference"], "task_id": task["task_id"], "repeat": task["repeat"],
         "seed": task["seed"], "settings": task["settings"], "engine": engine, "started_at": utc(),
         "status": "running", "stage": "data", "compile_status": "not_run", "sampling_status": "not_run", "timings": {}}

    def checkpoint(stage):
        r["stage"] = stage
        write_json(result_path, r)

    def timed(name, f):
        checkpoint(name)
        t = time.perf_counter()
        try:
            return f()
        finally:
            r["timings"][name + "_s"] = time.perf_counter()-t
            write_json(result_path, r)

    try:
        source, data = timed("data", lambda: load_case(db, task))
        if engine == "httpstan":
            isolate_httpstan_cache()
        if engine == "cmdstan":
            adapter = ENGINES[engine]()
            r["timings"]["import_s"] = None  # native CLI, not zero seconds
        else:
            adapter = timed("import", ENGINES[engine])
        timed("compile", lambda: adapter.compile(source, data, task, folder))
        if task.get("reuse_model"):
            # This is a cache-eligible construction call, not a measured native cache hit.
            r["timings"]["cached_build_s"] = r["timings"].pop("compile_s")
        r["compile_status"] = "pass"
        r["timings"].update(timed("sample", lambda: adapter.sample(data, task, folder)))
        r["sampling_status"] = "pass"
        draws = timed("extract", lambda: adapter.extract(task))
        if plan.get("save_draws") and not task.get("preflight"):
            try:
                import numpy as np
                # Safe npz: numeric arrays only, names stored separately.
                names = sorted(draws)
                if sum(draws[n].nbytes for n in names) <= plan["max_draw_bytes"]:
                    np.savez_compressed(folder / "draws.npz", draws=np.stack([draws[n] for n in names], axis=-1))
                    write_json(folder / "draw_names.json", names)
                    r["raw_draws_status"] = "saved"
                else:
                    r["raw_draws_status"] = "size_limit"
            except (OSError, ValueError):
                traceback.print_exc()
                r["raw_draws_status"] = "error"
        r["timings"]["inference_s"] = sum(r["timings"].get(k) or 0 for k in ("sample_s", "extract_s"))
        r["timings"]["pipeline_s"] = sum(r["timings"].get(k) or 0 for k in ("import_s", "compile_s", "cached_build_s", "sample_s", "extract_s"))
        r["timings"]["cached_pipeline_s" if task.get("reuse_model") else "cold_pipeline_s"] = r["timings"]["pipeline_s"]
        # Import numerical analysis only after timing the backend and extraction.
        def analysis():
            from .accuracy import analyze
            ref_error = None
            try:
                reference = load_reference(db, task)
            except Exception as exc:
                traceback.print_exc()
                reference = {}
                ref_error = f"{type(exc).__name__}: {exc}"
            result = analyze(draws, reference, task["settings"], plan["thresholds"])
            if ref_error:
                result["accuracy"]["status"] = "reference_error"
                result["reference_error"] = ref_error
                result["status"] = "reference_error"
            elif task["reference"] and not task["has_reference"]:
                result["reference_error"] = "Referenced file not available in locked PosteriorDB"
                result["accuracy"]["status"] = "reference_error"
                result["status"] = "reference_error"
            return result
        analysis_result = timed("analysis", analysis)
        params = analysis_result.pop("parameters")
        write_json(folder / "parameters.json", params)
        r.update(analysis_result)
        if "n_leapfrog__" in draws:
            import numpy as np
            r["leapfrog_total"] = float(np.sum(draws["n_leapfrog__"]))
        ess = r["diagnostics"].get("ess_bulk_min")
        infer = r["timings"]["sample_s"]
        r["ess_bulk_min_per_s"] = ess/infer if ess is not None and infer > 0 else None
        r["stage"] = "complete"
    except Exception as exc:
        traceback.print_exc()
        r["status"] = r["stage"] + "_error"
        r["error"] = f"{type(exc).__name__}: {exc}"[-16000:]
        if r["stage"] == "compile":
            r["compile_status"] = "fail"
        elif r["stage"] == "sample":
            r["sampling_status"] = "fail"
    r.update(finished_at=utc(), worker_wall_s=time.perf_counter()-started)
    write_json(result_path, r)
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--engine", required=True)
    p.add_argument("--db", required=True)
    p.add_argument("--folder", required=True)
    args = p.parse_args()
    folder = Path(args.folder).resolve()
    execute(read_json(args.task), read_json(args.plan), args.engine, Path(args.db).resolve(), folder, folder / "result.json")


if __name__ == "__main__":
    main()
