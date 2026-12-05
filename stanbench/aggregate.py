"""Reconcile every expected result, compare peers and publish compact CSV/JSON."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import shutil
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .accuracy import comparison, valid
from .common import read_json, utc, write_json
from .supervisor import empty_result


OK = {"pass", "accuracy_warning", "diagnostic_warning", "accuracy_mismatch", "no_reference", "partial", "reference_error"}
TIMES = ("import_s", "compile_s", "sample_s", "extract_s", "inference_s", "pipeline_s", "analysis_s", "data_s", "warmup_chain_max_s", "sampling_chain_max_s", "cached_build_s", "cold_pipeline_s", "cached_pipeline_s")
ORDER = {"pass": 0, "no_reference": 1, "partial": 2, "accuracy_warning": 3, "diagnostic_warning": 4, "reference_error": 5, "accuracy_mismatch": 6}


def worst(statuses):
    return max(statuses, key=lambda x: (ORDER.get(x, 10), x), default="missing")


def csv_file(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def classify(r):
    status = r["status"]
    if status in OK:
        return {"pass": "No flagged checks", "no_reference": "No reference posterior", "partial": "Incomplete parameter coverage",
                "accuracy_mismatch": "Marginal reference disagreement", "diagnostic_warning": "Convergence or HMC diagnostic warning",
                "accuracy_warning": "Marginal quantile or MCSE warning", "reference_error": "Reference read/coverage error"}[status]
    text = (str(r.get("error", "")) + "\n" + str(r.get("log_tail", ""))).lower()
    if status == "timeout":
        return f'Timeout during {r.get("stage")}'
    if status in ("missing", "budget_exceeded"):
        return "Missing shard/task artifact" if status == "missing" else "Shard time budget exhausted"
    # Heuristics only. Actual exception and logs are retained for review.
    if any(x in text for x in ("out of memory", "cannot allocate memory", "cc1plus: killed", "killed signal", "c1060", "bad_alloc")):
        return "Possible memory exhaustion"
    if any(x in text for x in ("syntax error", "semantic error", "parser error", "ill-typed", "identifier not in scope")):
        return "Stan translation or language compatibility"
    if any(x in text for x in ("dll load failed", "unresolved external", "undefined reference", "lnk2001", "lnk2019", "library not found", "dyld")):
        return "Native linking or library loading"
    if any(x in text for x in ("permission denied", "access is denied", "no space left", "disk full", "winerror 5")):
        return "Filesystem or permissions"
    if any(x in text for x in ("failed to establish", "could not resolve", "connection reset", "http error", "ssl", "certificate verify", "network")):
        return "Network or dependency download"
    if any(x in text for x in ("rejecting initial value", "initialization failed", "initialization between", "log probability evaluates")):
        return "Sampler initialization"
    if "include path" in text or "notimplementederror" in text:
        return "Unsupported interface or language feature"
    return f'{r.get("stage", "unknown").capitalize()} failure (inspect log)'


def stat_row(r, job, plan):
    d, a = r.get("diagnostics", {}), r.get("accuracy", {})
    return {"run_id": plan["run_id"], "run_attempt": plan["run_attempt"], "run_date_utc": plan["started_at"],
            **{k: r.get(k) for k in ("case", "model", "dataset", "reference", "task_id", "repeat", "seed", "engine", "runner", "job_id", "status", "stage", "compile_status", "sampling_status", "finished_at")},
            "runner_session_id": r.get("runner_session_id"), "execution_attempt": r.get("execution_attempt") or job.get("artifact_run_attempt"),
            "execution_order": r.get("execution_order"), "build_mode": r.get("build_mode"), "raw_draws_status": r.get("raw_draws_status"),
            "leapfrog_total": r.get("leapfrog_total"),
            "sample_seconds_per_leapfrog": (r.get("timings", {}).get("sample_s") / r["leapfrog_total"] if valid(r.get("leapfrog_total")) and r["leapfrog_total"] > 0 and valid(r.get("timings", {}).get("sample_s")) else None),
            "compiler_version": job.get("versions", {}).get("compiler_version"), "compiler_path": job.get("versions", {}).get("compiler_path"),
            "reason": classify(r), "error": r.get("error") or r.get("reference_error"),
            "setup_s": job.get("setup_s"), "source_sha": plan["sources"][r["engine"]]["sha"],
            "branch": plan["sources"][r["engine"]]["branch"], "posteriordb_sha": plan["sources"]["posteriordb"]["sha"],
            "pystan3_sha": plan["sources"]["pystan3"]["sha"] if r["engine"] == "httpstan" else None,
            "package_version": job.get("versions", {}).get("package_version"), "httpstan_version": job.get("versions", {}).get("httpstan_version"),
            "stan_version": job.get("versions", {}).get("stan_version"), "math_version": job.get("versions", {}).get("math_version"),
            "stanc_version": job.get("versions", {}).get("stanc_version"),
            "stanc_sha256": job.get("versions", {}).get("stanc_sha256"),
            "stanc_release_tag": job.get("versions", {}).get("stanc_release_tag"),
            "stanc_asset_id": job.get("versions", {}).get("stanc_asset_id"),
            "compiler": job.get("versions", {}).get("compiler"),
            "architecture": job.get("machine", {}).get("architecture"), "cpu_model": job.get("machine", {}).get("cpu_model"),
            "python_version": job.get("machine", {}).get("python_version"), "runner_image_version": job.get("machine", {}).get("runner_image_version"),
            "windows_profile": job.get("versions", {}).get("windows_profile"),
            **{k: r.get("settings", {}).get(k) for k in ("chains", "warmup", "draws", "adapt_delta", "max_treedepth")},
            **{k: r.get("timings", {}).get(k) for k in TIMES},
            **{k: r.get(k) for k in ("process_wall_s", "peak_tree_rss_mib", "ess_bulk_min_per_s", "available_parameters", "summarized_parameters")},
            "accuracy_status": a.get("status"), "diagnostic_status": d.get("status"), "diagnostic_issues": d.get("issues", []),
            "reference_parameters": a.get("reference_parameters"), "compared_parameters": a.get("compared"),
            "failed_parameters": len(a.get("failed_parameters", [])), "missing_parameters": len(a.get("missing", [])), "omitted_parameters": len(a.get("omitted", [])),
            **{k: a.get(k) for k in ("max_mean_effect", "max_sd_effect", "max_quantile_effect")},
            **{k: d.get(k) for k in ("rhat_max", "ess_bulk_min", "ess_tail_min", "divergences", "treedepth_hits", "bfmi_min")}}


def reconcile(plan, artifacts):
    artifacts = Path(artifacts)
    jobs, results, errors = {}, {}, []
    expected = {(j["job_id"], t["task_id"], e): ({**j, "engine": e}, t)
                for j in plan["matrix"] for t in plan["shards"][j["shard"]]
                for e in (plan["engines"] if plan.get("paired") else [j["engine"]])}
    for path in sorted(artifacts.rglob("job.json")):
        try:
            job = read_json(path)
            if str(job["run_id"]) != str(plan["run_id"]) or str(job["run_attempt"]) != str(plan["run_attempt"]):
                raise ValueError("Artifact from different run/attempt")
            if job["job_id"] not in {x["job_id"] for x in plan["matrix"]}:
                raise ValueError("Unknown job")
            if job["job_id"] in jobs:
                raise ValueError("Duplicate job artifact")
            jobs[job["job_id"]] = job
        except Exception as exc:
            errors.append(f"{path}: {exc}")
            continue
        for f in sorted(path.parent.glob("tasks/*/result.json")):
            try:
                r = read_json(f)
                key = (job["job_id"], r["task_id"], r["engine"])
                if key not in expected or key in results:
                    raise ValueError("Unknown or duplicate result")
                j, task = expected[key]
                for name, value in (("case", task["case"]), ("repeat", task["repeat"]), ("seed", task["seed"]), ("engine", j["engine"]), ("runner", j["runner"]), ("job_id", j["job_id"])):
                    if r.get(name) != value:
                        raise ValueError(f"Result mismatch: {name}")
                if str(r.get("run_id")) != str(plan["run_id"]) or str(r.get("run_attempt")) != str(plan["run_attempt"]):
                    raise ValueError("Result run identity mismatch")
                if plan.get("paired") and (not job.get("runner_session_id") or r.get("runner_session_id") != job["runner_session_id"] or str(r.get("execution_attempt")) != str(job.get("execution_attempt")) or (job.get("artifact_run_attempt") is not None and str(job["execution_attempt"]) != str(job["artifact_run_attempt"]))):
                    raise ValueError("Runner session or execution attempt mismatch")
                if r.get("settings") != task["settings"]:
                    raise ValueError("Settings mismatch")
                pp = f.with_name("parameters.json")
                params = read_json(pp) if pp.exists() else []
                if r.get("status") in OK and not params:
                    raise ValueError("Completed result missing scalar summaries")
                results[key] = (r, params)
            except Exception as exc:
                errors.append(f"{f}: {exc}")
    out = []
    for key, (j, task) in expected.items():
        if key in results:
            r, params = results[key]
        else:
            r = empty_result(task, j["engine"], "missing", "Expected result not present; inspect Actions job", "artifact")
            r.update(runner=j["runner"], job_id=j["job_id"])
            params = []
        job = jobs.get(j["job_id"], {})
        if plan.get("paired"):
            job = {**job, **job.get("engine_setups", {}).get(j["engine"], {})}
        out.append((r, params, job))
    return out, jobs, errors


def med(values):
    a = [v for v in values if valid(v)]
    return statistics.median(a) if a else None


def groups(rows):
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r["case"], r["engine"], r["runner"])].append(r)
    out = []
    for (case, engine, runner), records in sorted(buckets.items()):
        compiled = [r for r in records if r["compile_status"] == "pass"]
        completed = [r for r in records if r["status"] in OK]
        r = {"case": case, "model": records[0]["model"], "dataset": records[0]["dataset"], "engine": engine, "runner": runner, "runner_session_id": records[0].get("runner_session_id"), "cpu_model": records[0].get("cpu_model"),
             "status": worst(r["status"] for r in records), "attempts": len(records), "compiled": len(compiled), "cold_compiles": sum(x.get("build_mode") == "cold" for x in compiled),
             "sampled": sum(x["sampling_status"] == "pass" for x in records), "completed": len(completed),
             "passed": sum(x["status"] == "pass" for x in records), "counts": dict(Counter(x["status"] for x in records)),
             "reason": "; ".join(sorted({x["reason"] for x in records if x["status"] != "pass"})) or "No flagged checks"}
        for k in TIMES:
            pool = compiled if k == "compile_s" else [x for x in records if x.get("compile_status") != "not_run"] if k == "import_s" else completed
            r[k] = med(x[k] for x in pool)
        for k in ("ess_bulk_min_per_s", "peak_tree_rss_mib", "max_mean_effect", "max_sd_effect", "max_quantile_effect", "rhat_max", "ess_bulk_min", "ess_tail_min", "divergences", "bfmi_min", "leapfrog_total", "sample_seconds_per_leapfrog"):
            r[k] = med(x.get(k) for x in completed)
        for k in ("compile_s", "sample_s", "inference_s", "pipeline_s"):
            vals = [x[k] for x in (compiled if k == "compile_s" else completed) if valid(x[k])]
            r[k+"_min"] = min(vals, default=None)
            r[k+"_max"] = max(vals, default=None)
        accuracy_order = {"pass": 0, "unavailable": 1, "partial": 2, "warning": 3, "reference_error": 4, "mismatch": 5}
        r["accuracy_status"] = max((x["accuracy_status"] or "unavailable" for x in records), key=lambda x: accuracy_order.get(x, 6))
        r["diagnostic_status"] = "warning" if any(x["diagnostic_status"] == "warning" for x in records) else "pass" if completed and all(x["diagnostic_status"] == "pass" for x in completed) else "unavailable"
        out.append(r)
    return out


def peers(entries, threshold):
    """Paired replicate comparisons: same OS across engines and same engine across OS."""
    buckets = defaultdict(list)
    for r, params, _ in entries:
        if r["status"] in OK and params:
            # Ref-named parameters if reference exists, otherwise common scalar output names.
            mapping = {p["parameter"]: p for p in params if not p["parameter"].endswith("__")}
            if any("ref_mean" in p for p in params):
                mapping = {n: p for n, p in mapping.items() if "ref_mean" in p}
            buckets[(r["case"], r["repeat"])].append((r, mapping))
    output = []
    for (case, repeat), values in sorted(buckets.items()):
        for (a, aa), (b, bb) in itertools.combinations(values, 2):
            if a["runner"] != b["runner"] and a["engine"] != b["engine"]:
                continue
            shared = sorted(set(aa)&set(bb))
            if not shared:
                continue
            cmp = comparison({k: aa[k] for k in shared}, {k: bb[k] for k in shared}, threshold, independent=False)
            # Peer tests are advisory: shared seeds and uncertain cross-engine dependence.
            output.append({"case": case, "repeat": repeat, "engine_a": a["engine"], "runner_a": a["runner"], "engine_b": b["engine"], "runner_b": b["runner"],
                           "axis": "engine" if a["runner"] == b["runner"] else "os", "peer_status": cmp["status"],
                           "peer_diagnostics_a": a.get("diagnostics", {}).get("status"), "peer_diagnostics_b": b.get("diagnostics", {}).get("status"),
                           "common_parameters": len(shared), "only_a": len(set(aa)-set(bb)), "only_b": len(set(bb)-set(aa)),
                           "failed_parameters": cmp["failed_parameters"], "warning_parameters": cmp["warning_parameters"],
                           **{k: cmp[k] for k in ("max_mean_effect", "max_sd_effect", "max_quantile_effect")}})
    return output


def annotate_context(rows, peer_rows):
    by_case = defaultdict(list)
    for r in rows:
        by_case[r["case"]].append(r)
    for r in rows:
        same = [x for x in by_case[r["case"]] if x is not r and x["repeat"] == r["repeat"]]
        same_engine = [x for x in same if x["engine"] == r["engine"]]
        same_os = [x for x in same if x["runner"] == r["runner"]]
        others_pass = [x for x in same if x["status"] == "pass"]
        if r["status"] == "pass":
            hint = "Reference and diagnostics passed"
        elif r["status"] == "missing":
            hint = "Infrastructure: missing expected artifact"
        elif r["status"] == "setup_error":
            hint = "Infrastructure: backend setup failed before model compilation"
        elif same_engine and all(x["status"] == r["status"] for x in same_engine) and any(x["engine"] != r["engine"] for x in others_pass):
            hint = "Same engine fails on other OS; inspect backend/version differences"
        elif same_os and any(x["status"] == "pass" for x in same_os) and any(x["status"] == "pass" for x in same_engine):
            hint = "Other engines on this OS and this engine on another OS pass; inspect OS/toolchain interaction"
        elif same and all(x["status"] == r["status"] for x in same):
            hint = "Shared across implementations/platforms; inspect model, data, settings or reference"
        elif r["status"] in ("diagnostic_warning", "accuracy_mismatch", "accuracy_warning"):
            hint = "Check parameter diagnostics and reference comparison; repeat with a higher draw budget before attributing cause"
        else:
            hint = "Inspect stage and captured native error; cause not established"
        r["triage_hint"] = hint
    # Keep peer disagreements as advisory signals, not hard fail labels.
    counters = Counter()
    for p in peer_rows:
        if p["peer_status"] == "mismatch":
            for k in ("a", "b"):
                counters[(p["case"], p["repeat"], p[f"engine_{k}"], p[f"runner_{k}"])] += 1
    for r in rows:
        r["peer_mismatches"] = counters[(r["case"], r["repeat"], r["engine"], r["runner"])]


def paired_speedups(rows):
    """Median of ratios within same runner/session/model/repeat, not ratio of unrelated medians."""
    buckets = defaultdict(list)
    for r in rows:
        if r.get("runner_session_id") and r.get("sampling_status") == "pass":
            buckets[(r["runner_session_id"], r["job_id"], r["case"], r["repeat"], r.get("execution_attempt"))].append(r)
    ratios = defaultdict(list)
    for batch in buckets.values():
        if len({r["engine"] for r in batch}) != len(batch):
            raise ValueError("Duplicate engine in timing pair")
        baseline = next((r for r in batch if r["engine"] == "cmdstan"), None)
        if not baseline:
            continue
        for row in batch:
            if row["engine"] == "cmdstan" or row.get("seed") != baseline.get("seed"):
                continue
            for phase in ("compile_s", "cached_build_s", "sample_s", "extract_s", "inference_s", "cold_pipeline_s", "cached_pipeline_s", "sample_seconds_per_leapfrog"):
                a, b = baseline.get(phase), row.get(phase)
                if not (valid(a) and valid(b) and a > 0 and b > 0):
                    continue
                key = (row["case"], row["runner"], row["engine"], phase, row["runner_session_id"])
                ratios[(*key, "all")].append(a/b)
                if row["status"] == baseline["status"] == "pass":
                    ratios[(*key, "pass")].append(a/b)
    return [{"case": k[0], "runner": k[1], "engine": k[2], "phase": k[3], "runner_session_id": k[4], "quality": k[5], "speedup": med(v), "pairs": len(v), "min_speedup": min(v), "max_speedup": max(v)} for k, v in sorted(ratios.items())]


def speedup_summary(paired):
    grouped = defaultdict(list)
    for r in paired:
        grouped[(r["runner"], r["engine"], r["phase"], r["quality"])].append(r["speedup"])
    return [{"runner": k[0], "engine": k[1], "phase": k[2], "quality": k[3], "models": len(v), "geometric_mean_speedup": math.exp(statistics.mean(math.log(x) for x in v)), "median_speedup": med(v)} for k, v in sorted(grouped.items())]


def aggregate(plan, artifacts, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    # Only replace generated content; never overwrite site source.
    cases_dir = out / "cases"
    if cases_dir.exists():
        shutil.rmtree(cases_dir)
    entries, jobs, errors = reconcile(plan, artifacts)
    rows = [stat_row(r, j, plan) for r, _, j in entries]
    peer_rows = peers(entries, plan["thresholds"])
    annotate_context(rows, peer_rows)
    grouped = groups(rows)
    by_case = defaultdict(list)
    for r, params, j in entries:
        by_case[r["case"]].append((r, params, j))
    row_by_key = {(r["job_id"], r["task_id"], r["engine"]): r for r in rows}
    parameter_rows = []
    model_index = []
    from hashlib import sha256
    for case, values in sorted(by_case.items()):
        key = sha256(case.encode()).hexdigest()[:20]
        model_rows = [row_by_key[(r["job_id"], r["task_id"], r["engine"])] for r, _, _ in values]
        param_rows = []
        detail = []
        for r, params, j in values:
            row = row_by_key[(r["job_id"], r["task_id"], r["engine"])]
            detail.append({"result": row, "parameters": params, "log_tail": r.get("log_tail"), "accuracy": r.get("accuracy"), "diagnostics": r.get("diagnostics")})
            for p in params:
                param_rows.append({"run_id": plan["run_id"], "run_attempt": plan["run_attempt"], "case": case,
                                   "engine": r["engine"], "runner": r["runner"], "repeat": r["repeat"], **p})
        # Per-model details loaded on demand, not all scalar stats on the main page.
        case_peers = [p for p in peer_rows if p["case"] == case]
        write_json(cases_dir / f"{key}.json", {"case": case, "attempts": detail, "peers": case_peers})
        csv_file(cases_dir / f"{key}.csv", param_rows, fields=None if param_rows else ["case", "engine", "runner", "repeat", "parameter"])
        parameter_rows.extend(param_rows)
        model_index.append({"case": case, "model": model_rows[0]["model"], "dataset": model_rows[0]["dataset"], "reference": model_rows[0]["reference"],
                            "status": worst(x["status"] for x in model_rows), "counts": dict(Counter(x["status"] for x in model_rows)),
                            "detail": f"cases/{key}.json", "csv": f"cases/{key}.csv"})
    job_rows = [{**j, "artifact_status": "present" if j["job_id"] in jobs else "missing", **jobs.get(j["job_id"], {})} for j in plan["matrix"]]
    metadata = {k: v for k, v in plan.items() if k not in ("matrix", "shards", "excluded")}
    metadata.update(finished_at=utc(), expected=len(rows), received=sum(r["status"] != "missing" for r in rows), models=len(model_index),
                    status_counts=dict(Counter(r["status"] for r in rows)), excluded_count=len(plan["excluded"]), artifact_errors=errors,
                    jobs=job_rows, runners=list(dict.fromkeys(j["runner"] for j in plan["matrix"])), engines=plan["engines"] if plan.get("paired") else list(dict.fromkeys(j["engine"] for j in plan["matrix"])) )
    write_json(out / "metadata.json", metadata)
    paired = paired_speedups(rows) if plan.get("paired") else []
    write_json(out / "overview.json", {"models": model_index, "groups": grouped, "paired_speedups": paired})
    csv_file(out / "paired_speedups.csv", paired, fields=None if paired else ["case", "runner", "engine", "phase", "quality", "speedup", "pairs"])
    csv_file(out / "paired_summary.csv", speedup_summary(paired), fields=None if paired else ["runner", "engine", "phase", "quality", "models", "geometric_mean_speedup"])
    write_json(out / "runners.json", [{"job_id": j["job_id"], "runner_session_id": j.get("runner_session_id"), "machine": j.get("machine")} for j in job_rows])
    write_json(out / "environments.json", [{"job_id": j["job_id"], "runner_session_id": j.get("runner_session_id"), "engines": j.get("engine_setups", {})} for j in job_rows])
    write_json(out / "plan.json", plan)
    csv_file(out / "results.csv", rows)
    csv_file(out / "model_summary.csv", grouped)
    csv_file(out / "parameters.csv", parameter_rows, fields=None if parameter_rows else ["run_id", "case", "engine", "runner", "repeat", "parameter"])
    csv_file(out / "peer_comparisons.csv", peer_rows, fields=None if peer_rows else ["case", "engine_a", "runner_a", "engine_b", "runner_b", "peer_status"])
    csv_file(out / "excluded.csv", plan["excluded"], fields=None if plan["excluded"] else ["case", "reason"])
    csv_file(out / "jobs.csv", [{**j, **j.get("machine", {}), **j.get("versions", {})} for j in job_rows])
    summary = [f'# Stan benchmark · {plan["profile"]}', f'Run `{plan["run_id"]}` / attempt `{plan["run_attempt"]}` · {plan["started_at"]}',
               f'Cases: {len(model_index)} | Expected attempts: {len(rows)} | Received: {metadata["received"]}', "", "| Status | Attempts |", "|---|---:|"]
    summary += [f"| {k} | {v} |" for k, v in sorted(metadata["status_counts"].items())]
    summary += ["", "Failure classifications are heuristics, not proven root causes. See the model detail, logs and CSVs."]
    (out / "summary.md").write_text("\n".join(summary)+"\n", encoding="utf-8")
    print("\n".join(summary))
    return metadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True)
    p.add_argument("--artifacts", required=True)
    p.add_argument("--output", default="docs/data")
    args = p.parse_args()
    aggregate(read_json(args.plan), args.artifacts, args.output)


if __name__ == "__main__":
    main()
