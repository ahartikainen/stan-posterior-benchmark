"""Resolve commits and create a deterministic experiment manifest and shard matrix."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from .catalog import discover, load_case, load_reference
from .common import checkout, gh_output, read_json, resolve_sources, stable_seed, task_id, utc, write_json


def choose_cases(catalog, config, profile, pattern=None):
    import fnmatch

    rules = config["profiles"][profile]
    if config.get("paired"):
        selection = read_json(config["reference_selection"])
        names = [c["case"] for c in selection["cases"]]
        if len(names) != 50 or len(set(names)) != 50:
            raise ValueError("Expected 50 distinct fixed reference cases")
        by_name = {c["case"]: c for c in catalog}
        if profile == "smoke" and not pattern:
            names = config["smoke_cases"][:rules["limit"]]
        if pattern:
            names = [n for n in names if fnmatch.fnmatchcase(n, pattern)]
        chosen = []
        for name in names:
            c = by_name.get(name)
            if not c or not c["available"] or not c["has_reference"]:
                raise ValueError(f"Required case/source/reference missing: {name}")
            chosen.append(c)
        excluded = [{**c, "reason": "Outside fixed selection"} for c in catalog if c["case"] not in names]
        return chosen, excluded
    chosen, excluded = [], []
    for case in catalog:
        reason = config.get("exclude", {}).get(case["case"])
        if not case["available"]:
            reason = reason or "Stan source or dataset unavailable"
        if pattern and not fnmatch.fnmatchcase(case["case"], pattern):
            reason = reason or "Does not match filter"
        if not pattern and rules["reference_only"] and not case["has_reference"]:
            reason = reason or "Profile requires reference draws"
        if reason:
            excluded.append({**case, "reason": reason})
        else:
            chosen.append(case)
    # Select a mix of small, medium and large posteriors, not just alphabetical first N.
    chosen.sort(key=lambda c: (c["dimension"] if c["dimension"] is not None else 10**9, c["data_bytes"] or 0, c["case"]))
    limit = rules["limit"] if not pattern else None
    if limit is not None and len(chosen) > limit:
        preferred = [c for name in config["smoke_cases"] for c in chosen if c["case"] == name]
        if profile == "smoke":
            preferred = preferred[:limit]
            pool = [c for c in chosen if c not in preferred and c["model"] not in {x["model"] for x in preferred}]
            pool += [c for c in chosen if c not in preferred and c not in pool]
            keep = preferred + pool[:limit-len(preferred)]
        else:
            keep = [chosen[round(i * (len(chosen)-1) / max(1, limit-1))] for i in range(limit)]
        excluded.extend({**c, "reason": "Outside selected profile subset"} for c in chosen if c not in keep)
        chosen = keep
    return chosen, excluded


def make_plan(config, catalog, sources, profile, repeats=1, pattern=None, shard_size=None, windows_profile=None):
    if not 1 <= repeats <= 5:
        raise ValueError("Repeats must be 1..5")
    chosen, excluded = choose_cases(catalog, config, profile, pattern)
    if not chosen:
        raise ValueError("No eligible cases selected")
    rules = config["profiles"][profile]
    tasks = []
    for case in chosen:
        for rep in range(1, repeats+1):
            override = config.get("case_overrides", {}).get(case["case"], {})
            settings = {k: config[k] for k in ("chains", "adapt_delta", "max_treedepth", "timeout_minutes", "max_parameters", "build_jobs")}
            settings.update({"warmup": rules["warmup"], "draws": rules["draws"]})
            settings.update(override)
            if settings["chains"] < 2 or settings["draws"] < 4 or settings["warmup"] < 1:
                raise ValueError(f"Invalid MCMC settings for {case['case']}")
            tasks.append({**case, "repeat": rep, "task_id": task_id(case["case"], rep),
                          "seed": stable_seed(config["seed"], case["case"], rep), "settings": settings})
    # Balance by rough cost, distributing big cases to different shards.
    paired = config.get("paired", False)
    n_platforms = len(config["runners"]) * (1 if paired else len(config["engines"]))
    max_shards = 240 // n_platforms
    if max_shards < 1:
        raise ValueError("Too many platform/engine combinations")
    n_shards = min(max_shards, max(1, math.ceil((len(chosen) if paired else len(tasks)) / (shard_size or config["shard_size"]))))
    bins = [[] for _ in range(n_shards)]
    def cost(t):
        return 1 + math.log1p(t["dimension"] or 1) + math.log1p(t["data_bytes"] or 1) / 3
    loads = [0.0] * n_shards
    units = [[t for t in tasks if t["case"] == c["case"]] for c in chosen] if paired else [[t] for t in tasks]
    for unit in sorted(units, key=lambda u: sum(cost(t) for t in u), reverse=True):
        i = min(range(n_shards), key=lambda k: (loads[k], len(bins[k]), k))
        bins[i].extend(unit)
        loads[i] += sum(cost(t) for t in unit)
    matrix = [{"runner": runner, "engine": engine, "shard": i, "job_id": f"{runner}-{engine}-{i:03d}"}
              for runner in config["runners"] for engine in (["paired"] if paired else config["engines"]) for i in range(n_shards)]
    return {"schema": 1, "started_at": utc(), "run_id": os.getenv("GITHUB_RUN_ID", "local"),
            "run_attempt": os.getenv("GITHUB_RUN_ATTEMPT", "1"), "benchmark_sha": os.getenv("GITHUB_SHA"),
            "repository": os.getenv("GITHUB_REPOSITORY"), "profile": profile, "sources": sources,
            "python": config["python"], "build_jobs": config["build_jobs"], "windows_profile": windows_profile or config["windows_profile"],
            "thresholds": config["thresholds"], "shard_budget_minutes": config["shard_budget_minutes"],
            "matrix": matrix, "shards": bins, "excluded": excluded, "catalog_count": len(catalog),
            "paired": paired, "engines": config["engines"], "setup_timeout_minutes": config.get("setup_timeout_minutes", 75),
            "save_draws": config.get("save_draws", False), "max_draw_bytes": config.get("max_draw_bytes", 0)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.json")
    p.add_argument("--profile", choices=["smoke", "standard", "full"], default="smoke")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--filter", default="")
    p.add_argument("--shard-size", type=int)
    p.add_argument("--windows-profile", choices=["official", "portable"])
    p.add_argument("--work", default="work")
    args = p.parse_args()
    if args.shard_size is not None and args.shard_size < 1:
        p.error("--shard-size must be positive")
    work = Path(args.work)
    config = read_json(args.config)
    if config.get("paired"):
        config["reference_selection"] = str(Path(args.config).resolve().parent / config["reference_selection"])
    sources = resolve_sources(config["sources"])
    db = checkout(sources["posteriordb"], work / "posteriordb")
    plan = make_plan(config, discover(db), sources, args.profile, args.repeats, args.filter or None, args.shard_size, args.windows_profile)
    if plan.get("paired"):
        if plan["windows_profile"] != "official":
            raise ValueError("Paired comparison requires the shared installed toolchain")
        # Preflight uses a stable, inexpensive reference case and a hierarchical case,
        # even when the requested performance benchmark is filtered to other models.
        catalog = {c["case"]: c for c in discover(db)}
        settings = {k: config[k] for k in ("chains", "adapt_delta", "max_treedepth", "timeout_minutes", "max_parameters", "build_jobs")}
        settings.update(warmup=1000, draws=1000)
        plan["preflight_tasks"] = []
        for name in ("Rate_1_data-Rate_1_model", "eight_schools-eight_schools_noncentered"):
            case = catalog[name]
            if not case["available"] or not case["has_reference"]:
                raise ValueError(f"Missing preflight case/reference {name}")
            plan["preflight_tasks"].append({**case, "repeat": 1, "task_id": task_id(name, 1), "seed": stable_seed(config["seed"], name, 1), "settings": settings})
        report = []
        seen = set()
        for task in [t for shard in plan["shards"] for t in shard] + plan["preflight_tasks"]:
            if task["case"] in seen:
                continue
            seen.add(task["case"])
            load_case(db, task)
            reference = load_reference(db, task)
            if not reference or len(reference) > task["settings"]["max_parameters"]:
                raise ValueError(f"Invalid or oversized reference: {task['case']}")
            report.append({"case": task["case"], "parameters": len(reference), "shape": list(next(iter(reference.values())).shape)})
        plan["reference_validation"] = report
        plan["preflight_matrix"] = [{"runner": r, "engine": "paired", "shard": 0, "job_id": f"{r}-preflight"} for r in config["runners"]]
    from .stanc_lock import lock_release

    if "cmdstan" in plan["engines"]:
        plan["cmdstan_stanc"] = lock_release(config.get("cmdstan_stanc_tag", "nightly"), work)
    write_json(work / "plan.json", plan)
    gh_output("matrix", {"include": plan["matrix"]})
    print(f'{len(plan["matrix"])} jobs; {sum(map(len, plan["shards"]))} tasks per engine/OS')


if __name__ == "__main__":
    main()
