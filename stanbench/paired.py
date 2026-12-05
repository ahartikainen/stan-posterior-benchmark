"""Sequential, same-runner benchmark; separate interpreter and native cache per engine."""
from __future__ import annotations

import argparse
import collections
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path

import psutil

from .catalog import discover, load_case, load_reference
from .common import checkout, read_json, stable_seed, task_id, utc, write_json
from .supervisor import cap_log, clear_model_cache, empty_result, log_tail, machine, supervised


ENGINES = ("cmdstan", "httpstan", "pystan2")
ROOT = Path(__file__).resolve().parents[1]


def order(case, repeat, engines=ENGINES):
    """Deterministic cyclic rotation; every engine occupies each position in 3 repeats."""
    engines = tuple(engines)
    offset = (stable_seed(0, case, 0) + repeat - 1) % len(engines)
    return engines[offset:] + engines[:offset]


def result_folder(task, engine):
    return f'{task["task_id"]}-{engine}'


def runner_details(work):
    info = machine()
    mem = psutil.virtual_memory()
    disk = shutil.disk_usage(work)
    info.update(kernel=platform.release(), os_version=platform.version(), available_ram_gib=mem.available / 2**30,
                disk_total_gib=disk.total / 2**30, disk_free_gib=disk.free / 2**30,
                python_executable=sys.executable, python_implementation=platform.python_implementation(),
                github_job=os.getenv("GITHUB_JOB"), runner_os=os.getenv("RUNNER_OS"), runner_arch=os.getenv("RUNNER_ARCH"),
                run_attempt=os.getenv("GITHUB_RUN_ATTEMPT"), cpu_load_percent=psutil.cpu_percent(interval=.2))
    try:
        info["cpu_affinity"] = psutil.Process().cpu_affinity()
    except (AttributeError, OSError, psutil.Error):
        pass
    try:
        freq = psutil.cpu_freq()
        if freq:
            info["cpu_frequency_mhz"] = freq._asdict()
    except (AttributeError, OSError, NotImplementedError):
        pass
    if os.name == "nt":
        try:
            cpu = subprocess.check_output(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json -Compress"], text=True, timeout=30)
            info["cpu_cim"] = json.loads(cpu)
            first = info["cpu_cim"][0] if isinstance(info["cpu_cim"], list) else info["cpu_cim"]
            info["cpu_model"] = first["Name"].strip()
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    elif sys.platform.startswith("linux"):
        for path, key in [("/sys/fs/cgroup/cpu.max", "cpu_quota"), ("/sys/fs/cgroup/memory.max", "memory_limit"), ("/proc/cpuinfo", "cpu_flags")]:
            try:
                value = Path(path).read_text()
                if key == "cpu_flags":
                    value = next((x.split(":", 1)[1].strip() for x in value.splitlines() if x.startswith("flags")), None)
                info[key] = value.strip() if value else None
            except OSError:
                pass
        try:
            info["filesystem"] = next((p.fstype for p in psutil.disk_partitions() if p.mountpoint == "/"), None)
        except OSError:
            pass
    return info


def base_environment(venv):
    env = os.environ.copy()
    bin_dir = venv / ("Scripts" if os.name == "nt" else "bin")
    py = bin_dir / ("python.exe" if os.name == "nt" else "python")
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CC", "CXX", "CL", "_CL_", "LINK", "_LINK_", "CFLAGS", "CXXFLAGS", "LDFLAGS"):
        env.pop(key, None)
    env.update(PATH=str(bin_dir) + os.pathsep + env["PATH"], VIRTUAL_ENV=str(venv), PYTHONPATH=str(ROOT),
               PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONNOUSERSITE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", STAN_NUM_THREADS="1")
    return py, env


def setup_one(plan_path, plan, engine, work, output, timeout):
    """Venv install and native setup run with the engine's own Python, never the controller's."""
    home = work / engine
    home.mkdir(parents=True, exist_ok=True)
    venv = home / "venv"
    py, env = base_environment(venv)
    logs = output / "setup" / engine
    logs.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    details_path = home / "setup.json"
    setup = {"setup_status": "fail"}
    try:
        steps = [([sys.executable, "-m", "venv", str(venv)], "venv"),
                 ([py, "-m", "pip", "install", "-r", str(ROOT / "requirements-ci.txt")], "dependencies"),
                 ([py, "-m", "stanbench.setup_engine", "--plan", plan_path, "--engine", engine,
                   "--work", home, "--output", details_path], "native")]
        for command, label in steps:
            left = timeout - (time.monotonic() - started)
            if left <= 0:
                raise TimeoutError("Backend setup budget exhausted")
            result = supervised(command, logs / f"{label}.log", left, env)
            if result["exit_code"] != 0 or result["timed_out"]:
                raise RuntimeError(f'{label} failed; exit={result["exit_code"]}; timed_out={result["timed_out"]}\n' + log_tail(logs / f"{label}.log", 6000))
        state = read_json(details_path)
        if not state.get("ok"):
            raise RuntimeError(state.get("error", "Missing setup success"))
        for key in state.get("removed_environment", []):
            env.pop(key, None)
        env.update(state["environment"])
        setup.update(setup_status="pass", versions=state["details"], native_setup_s=state["setup_s"])
        if engine != "cmdstan":
            # Measure fresh interpreter imports independently; never count interpreter startup as import.
            samples = []
            for i in range(5):
                left = timeout - (time.monotonic() - started)
                if left <= 0:
                    raise TimeoutError("Import test budget exhausted")
                statement = "import pystan" if engine == "pystan2" else "import stan; import httpstan"
                logfile = logs / f"import-{i}.log"
                proc = supervised([py, "-c", f"import time; t=time.perf_counter(); {statement}; print('IMPORT_SECONDS', time.perf_counter()-t)"], logfile, min(60, left), env)
                if proc["exit_code"] != 0 or proc["timed_out"]:
                    raise RuntimeError(f"Fresh import failed: {log_tail(logfile)}")
                line = next(x for x in log_tail(logfile).splitlines() if x.startswith("IMPORT_SECONDS "))
                samples.append(float(line.split()[1]))
            setup["import_samples_s"] = samples
    except Exception as exc:
        setup.update(setup_status="fail", setup_error=f"{type(exc).__name__}: {exc}"[-16000:])
        print(f"Backend setup failed: {engine}\n{setup['setup_error']}", flush=True)
    finally:
        setup["setup_s"] = time.monotonic() - started
        for path in logs.glob("*.log"):
            cap_log(path)
        # Preserve stage-specific Windows CI diagnostics on either success or failure.
        if engine == "httpstan":
            for path in (home / engine / "windows-logs").glob("*"):
                if path.is_file() and path.suffix in (".log", ".txt", ".json"):
                    cap_log(path)
                    shutil.copyfile(path, logs / path.name)
        write_json(logs / "setup.json", setup)
    return py, env, setup


def zip_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(path.name.removesuffix(".zip"), json.dumps(value))


def synthetic_cases(root, settings):
    """Real Stan programs with independent, analytically known reference distributions."""
    import numpy as np

    db = root / "posterior_database"
    rng = np.random.default_rng(20261205)
    shape = (4, 4000)
    theta = rng.normal(.5, 2**-.5, size=shape)
    normal = {"theta": theta, "shifted": theta + 1}
    normal.update({f"v[{i}]": rng.normal(size=shape) for i in (1, 2)})
    normal.update({f"m[{i},{j}]": rng.normal(size=shape) for i in (1, 2) for j in (1, 2)})
    models = [
        ("analytic_normal", "data { real y; } parameters { real theta; vector[2] v; matrix[2,2] m; } model { theta ~ normal(0,1); y ~ normal(theta,1); v ~ std_normal(); to_vector(m) ~ std_normal(); } generated quantities { real shifted = theta + 1; }", {"y": 1.0}, normal),
        ("analytic_beta", "data { int<lower=0> N; int<lower=0,upper=N> y; } parameters { real<lower=0,upper=1> p; } model { p ~ beta(2,3); y ~ binomial(N,p); }", {"N": 10, "y": 4}, {"p": rng.beta(6, 9, size=shape)}),
    ]
    for name, code, data, draws in models:
        source = db / "models" / "stan" / f"{name}.stan"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(code.encode())
        zip_json(db / "data" / "data" / f"{name}.json.zip", data)
        zip_json(db / "reference_posteriors" / "draws" / "draws" / f"{name}.json.zip", [{k: v[i].tolist() for k, v in draws.items()} for i in range(shape[0])])
        write_json(db / "posteriors" / f"{name}.json", {"model_name": name, "data_name": name, "reference_posterior_name": name})
    return [{**c, "repeat": 1, "task_id": task_id(c["case"], 1), "seed": stable_seed(12345, c["case"], 1), "settings": settings, "preflight": True, "analytic": True} for c in discover(root)]


def preflight_ok(result):
    a = result.get("accuracy", {})
    # Strict for analytic models, but a difficult real posterior can legitimately flag HMC.
    return (result.get("compile_status") == "pass" and result.get("sampling_status") == "pass"
            and result.get("status") in ("pass", "diagnostic_warning", "accuracy_warning")
            and a.get("reference_parameters", 0) > 0 and a.get("compared") == a.get("reference_parameters")
            and not a.get("missing") and not a.get("omitted")
            and (not result.get("analytic") or result.get("status") == "pass"))


def run_one(plan_path, plan, task, engine, py, env, setup, job_info, work, output, db, reuse, position, deadline):
    folder = output / "tasks" / result_folder(task, engine)
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "worker.log"
    scratch = work / engine / "models" / task_id(task["case"], 0)
    remaining = deadline - time.monotonic()
    result = None
    if setup["setup_status"] != "pass":
        result = empty_result(task, engine, "setup_error", setup.get("setup_error", "Setup failed"))
    elif remaining < 30:
        result = empty_result(task, engine, "budget_exceeded", "Runner wall budget exhausted; use smaller shards", "budget")
    else:
        try:
            if not reuse:
                if scratch.exists():
                    shutil.rmtree(scratch)
                if engine == "cmdstan":
                    native = Path(env["BENCH_CMDSTAN_HOME"]) / "benchmark_models" / scratch.name
                    if native.exists():
                        shutil.rmtree(native)
                clear_model_cache(engine, env, work)
            scratch.mkdir(parents=True, exist_ok=True)
            for name in ("result.json", "parameters.json", "draws.npz", "draw_names.json"):
                (scratch / name).unlink(missing_ok=True)
            for path in scratch.glob("chain-*"):
                if path.is_file():
                    path.unlink()
            write_json(scratch / "task.json", {**task, "paired": True, "reuse_model": reuse})
            task_env = dict(env)
            if engine == "httpstan":
                task_env["BENCH_HTTPSTAN_CACHE"] = str(scratch / "httpstan-cache")
                task_env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "stanbench/bootstrap"), str(ROOT)])
            proc = supervised([py, "-m", "stanbench.worker", "--task", scratch / "task.json", "--plan", plan_path,
                               "--engine", engine, "--db", db, "--folder", scratch], log,
                              min(remaining, task["settings"]["timeout_minutes"]*60), task_env)
            checkpoint = scratch / "result.json"
            result = read_json(checkpoint) if checkpoint.is_file() else empty_result(task, engine, "crash", "Worker exited before first checkpoint", "launch")
            result.update(proc)
            if proc["timed_out"] or proc["exit_code"] != 0 or result["status"] == "running":
                result["status"] = "timeout" if proc["timed_out"] else "crash"
                result["error"] = f'Worker {result["status"]} during {result["stage"]}; exit code {proc["exit_code"]}'
                if result["stage"] == "compile":
                    result["compile_status"] = "timeout" if proc["timed_out"] else "fail"
                if result["stage"] == "sample":
                    result["sampling_status"] = "timeout" if proc["timed_out"] else "fail"
            for name in ("parameters.json",):
                if (scratch / name).exists():
                    shutil.copyfile(scratch / name, folder / name)
            for path in scratch.glob("chain-*.log"):
                cap_log(path)
                shutil.copyfile(path, folder / path.name)
            if result.get("raw_draws_status") == "saved":
                raw = output.parent / "draws" / result_folder(task, engine)
                try:
                    raw.mkdir(parents=True, exist_ok=True)
                    for name in ("draws.npz", "draw_names.json"):
                        shutil.move(str(scratch / name), raw / name)
                    write_json(raw / "metadata.json", {"task": task, "engine": engine, "runner_session_id": job_info["runner_session_id"], "job_id": job_info["job_id"], "run_id": plan["run_id"], "execution_attempt": job_info["execution_attempt"]})
                except OSError as exc:
                    result["raw_draws_status"] = "error"
                    result["raw_draws_error"] = str(exc)
                    shutil.rmtree(raw, ignore_errors=True)
            if engine == "pystan2" and result["status"] in ("compile_error", "timeout", "crash"):
                for i, path in enumerate(Path(env["PYSTAN_STAN_HOME"]).glob("pystan-poc/model-*/build.log")):
                    if i == 3:
                        break
                    (folder / f"compiler-{i}.log").write_text(log_tail(path, 100000), encoding="utf-8")
        except Exception as exc:
            result = empty_result(task, engine, "supervisor_error", f"{type(exc).__name__}: {exc}", "supervisor")
    result.update(job_id=job_info["job_id"], runner=job_info["runner"], run_id=plan["run_id"], run_attempt=plan["run_attempt"],
                  runner_session_id=job_info["runner_session_id"], execution_attempt=job_info["execution_attempt"],
                  execution_order=position, build_mode="cache_eligible" if reuse else "cold", analytic=task.get("analytic", False),
                  finished_at=result.get("finished_at") or utc())
    if result.get("error"):
        result["log_tail"] = log_tail(log) or setup.get("setup_error")
    cap_log(log)
    write_json(folder / "result.json", result)
    print(f'{job_info["job_id"]}: {task["case"]} / {engine} / repeat {task["repeat"]}: {result["status"]}', flush=True)
    return result


def run_paired(plan_path, job_id, work, output, preflight=False):
    plan_path = Path(plan_path).resolve()
    plan = read_json(plan_path)
    if not plan.get("paired") or plan["windows_profile"] != "official":
        raise ValueError("Paired runs require the shared installed toolchain")
    job = next(j for j in plan["preflight_matrix" if preflight else "matrix"] if j["job_id"] == job_id)
    work, output = Path(work).resolve(), Path(output).resolve()
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    engines = tuple(e for e in ENGINES if e in plan["engines"])
    if set(engines) != set(ENGINES):
        raise ValueError("Paired runs require all three engines")
    deadline = time.monotonic() + plan["shard_budget_minutes"] * 60
    info = {**job, "run_id": plan["run_id"], "run_attempt": plan["run_attempt"], "started_at": utc(), "machine": runner_details(work),
            "runner_session_id": uuid.uuid4().hex, "execution_attempt": os.getenv("GITHUB_RUN_ATTEMPT", "1"), "setup_status": "running", "engine_setups": {}}
    write_json(output / "job.json", info)
    db = work / "posteriordb"
    if preflight:
        tasks = [{**t, "preflight": True} for t in plan["preflight_tasks"]]
    else:
        tasks = plan["shards"][job["shard"]]
    paths = ["/posterior_database/models/stan/"]
    for task in tasks:
        paths.extend([f'/posterior_database/data/data/{task["dataset"]}.json.zip',
                      f'/posterior_database/reference_posteriors/draws/draws/{task["reference"]}.json.zip'])
    checkout(plan["sources"]["posteriordb"], db, sparse=sorted(set(paths)))
    for task in tasks:
        load_case(db, task)
        load_reference(db, task)
    synthetic = work / "synthetic"
    if preflight:
        tasks = synthetic_cases(synthetic, tasks[0]["settings"]) + tasks
    setups = {}
    for engine in engines:
        budget = min(plan["setup_timeout_minutes"] * 60, max(0, deadline - time.monotonic()))
        setups[engine] = setup_one(plan_path, plan, engine, work, output, budget)
        info["engine_setups"][engine] = setups[engine][2]
        write_json(output / "job.json", info)
    info["setup_status"] = "pass" if all(s[2]["setup_status"] == "pass" for s in setups.values()) else "fail"
    info["setup_s"] = sum(s[2]["setup_s"] for s in setups.values())
    write_json(output / "job.json", info)
    by_case = collections.defaultdict(list)
    for task in tasks:
        by_case[task["case"]].append(task)
    results = []
    for case, repetitions in by_case.items():
        compiled = set()
        for task in sorted(repetitions, key=lambda t: t["repeat"]):
            for position, engine in enumerate(order(case, task["repeat"], engines), 1):
                py, env, setup = setups[engine]
                result = run_one(plan_path, plan, task, engine, py, env, setup, info, work, output,
                                 synthetic if task.get("analytic") else db, engine in compiled, position, deadline)
                results.append(result)
                if result.get("compile_status") == "pass":
                    compiled.add(engine)
                else:
                    compiled.discard(engine)
        # No reuse across cases, even when different datasets share identical Stan source.
        for engine in engines:
            scratch = work / engine / "models" / task_id(case, 0)
            shutil.rmtree(scratch, ignore_errors=True)
            if engine == "cmdstan" and setups[engine][1].get("BENCH_CMDSTAN_HOME"):
                shutil.rmtree(Path(setups[engine][1]["BENCH_CMDSTAN_HOME"]) / "benchmark_models" / scratch.name, ignore_errors=True)
    info.update(finished_at=utc(), tasks_completed=len(results), preflight=preflight)
    if preflight:
        info["preflight_passed"] = info["setup_status"] == "pass" and all(preflight_ok(r) for r in results)
    write_json(output / "job.json", info)
    if preflight and not info["preflight_passed"]:
        raise RuntimeError("Native preflight failed; see retained per-engine and model logs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True)
    p.add_argument("--job", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    run_paired(args.plan, args.job, args.work, args.output, args.preflight)


if __name__ == "__main__":
    main()
