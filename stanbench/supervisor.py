"""Shard orchestrator with process-tree timeouts, partial results and bounded artifacts."""
from __future__ import annotations

import argparse
import contextlib
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

from .common import checkout, read_json, utc, write_json


def terminate_tree(p):
    """Kill descendants even on Windows, where terminating only Python can leak clang/Stan."""
    try:
        proc = psutil.Process(p.pid)
        children = proc.children(recursive=True)
    except psutil.Error:
        children = []
    if os.name == "nt":
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, timeout=15, check=False)
    else:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(p.pid, signal.SIGKILL)
    for child in children:
        with contextlib.suppress(psutil.Error):
            child.kill()
    with contextlib.suppress(OSError):
        p.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        p.wait(timeout=15)


def supervised(cmd, log, timeout, env=None):
    """Return wall time, process-tree RSS estimate, exit code and timeout flag."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    peak = 0
    timeout_hit = False
    kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    with log.open("wb") as f:
        p = subprocess.Popen([str(x) for x in cmd], stdout=f, stderr=subprocess.STDOUT, env=env, **kwargs)
        try:
            while p.poll() is None:
                if time.monotonic()-start >= timeout:
                    timeout_hit = True
                    terminate_tree(p)
                    break
                try:
                    proc = psutil.Process(p.pid)
                    rss = 0
                    for child in [proc, *proc.children(recursive=True)]:
                        with contextlib.suppress(psutil.Error):
                            rss += child.memory_info().rss
                    peak = max(peak, rss)
                except psutil.Error:
                    pass
                time.sleep(0.25)
        finally:
            if p.poll() is None:
                terminate_tree(p)
    return {"process_wall_s": time.monotonic()-start, "peak_tree_rss_mib": peak/2**20, "exit_code": p.poll(), "timed_out": timeout_hit}


def log_tail(path, size=24000):
    if not Path(path).exists():
        return ""
    with Path(path).open("rb") as f:
        f.seek(max(0, Path(path).stat().st_size-size))
        return f.read().decode("utf-8", errors="replace")


def cap_log(path, limit=1_000_000):
    path = Path(path)
    if path.exists() and path.stat().st_size > limit:
        tail = log_tail(path, limit//2)
        with path.open("rb") as f:
            head = f.read(limit//2).decode("utf-8", errors="replace")
        path.write_text(head + "\n[... middle truncated ...]\n" + tail, encoding="utf-8")


def machine():
    info = {"platform": platform.platform(), "system": platform.system(), "architecture": platform.machine(),
            "processor": platform.processor(), "python_version": platform.python_version(),
            "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
            "ram_gib": psutil.virtual_memory().total/2**30, "runner_image": os.getenv("ImageOS"),
            "runner_image_version": os.getenv("ImageVersion"), "runner_name": os.getenv("RUNNER_NAME")}
    if platform.system() == "Linux":
        cpu = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        info["cpu_model"] = next((x.split(":", 1)[1].strip() for x in cpu.splitlines() if x.startswith("model name")), None)
    elif platform.system() == "Darwin":
        proc = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False)
        info["cpu_model"] = proc.stdout.strip() or None
    elif os.name == "nt":
        info["cpu_model"] = os.getenv("PROCESSOR_IDENTIFIER")
    return info


def clear_model_cache(engine, env, work):
    """Fresh model compile, not cold toolchain: never touch arbitrary user cache directories."""
    if engine == "pystan2":
        cache = Path(env["PYSTAN_STAN_HOME"]).resolve() / "pystan-poc"
        if not cache.is_relative_to(Path(work).resolve()):
            raise RuntimeError("Refusing to clear external cache")
        for pattern in ("model-*", "stanc-*"):
            for path in cache.glob(pattern):
                if path.is_dir():
                    shutil.rmtree(path)
                elif path.is_file():
                    path.unlink()
    elif engine == "httpstan":
        # appdirs is not reliably controlled by XDG_CACHE_HOME on all three platforms.
        # A fresh venv plus fresh CI runner owns its cache; for local runs use the
        # explicit worker-only cache patch below, which also propagates to spawned children.
        pass


def empty_result(task, engine, status, message, stage="setup"):
    return {"case": task["case"], "model": task["model"], "dataset": task["dataset"], "reference": task["reference"],
            "task_id": task["task_id"], "repeat": task["repeat"], "seed": task["seed"], "settings": task["settings"],
            "engine": engine, "status": status, "stage": stage, "compile_status": "not_run", "sampling_status": "not_run",
            "error": message, "timings": {}, "finished_at": utc()}


def run_shard(plan_path, job_id, work, output):
    plan_path = Path(plan_path).resolve()
    plan = read_json(plan_path)
    job = next(j for j in plan["matrix"] if j["job_id"] == job_id)
    engine = job["engine"]
    tasks = plan["shards"][job["shard"]]
    work, output = Path(work).resolve(), Path(output).resolve()
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", STAN_NUM_THREADS="1")
    job_info = {**job, "run_id": plan["run_id"], "run_attempt": plan["run_attempt"], "started_at": utc(), "machine": machine(), "setup_status": "running"}
    write_json(output / "job.json", job_info)
    setup_log = output / "setup.log"
    setup_file = work / "setup.json"
    setup_file.unlink(missing_ok=True)
    db = work / "posteriordb"
    try:
        # Fetch the locked database once per shard. Sparse checkout avoids downloading unrelated large reference draws.
        paths = ["/posterior_database/models/stan/"]
        for task in tasks:
            paths.append(f'/posterior_database/data/data/{task["dataset"]}.json.zip')
            if task["has_reference"]:
                paths.append(f'/posterior_database/reference_posteriors/draws/draws/{task["reference"]}.json.zip')
        checkout(plan["sources"]["posteriordb"], db, sparse=sorted(set(paths)))
        setup_proc = supervised([sys.executable, "-m", "stanbench.setup_engine", "--plan", plan_path,
                                 "--engine", engine, "--work", work, "--output", setup_file], setup_log, 120*60, env)
        setup = read_json(setup_file) if setup_file.exists() else {}
        job_info["setup_process"] = setup_proc
        job_info["setup_s"] = setup.get("setup_s", setup_proc["process_wall_s"])
        if not setup.get("ok") or setup_proc["exit_code"] != 0:
            raise RuntimeError(setup.get("error") or ("Engine setup timed out" if setup_proc["timed_out"] else f'Engine setup exited {setup_proc["exit_code"]}'))
        env.update(setup["environment"])
        job_info.update(setup_status="pass", versions=setup["details"])
    except Exception as exc:
        job_info.update(setup_status="fail", setup_error=f"{type(exc).__name__}: {exc}"[-16000:], setup_log_tail=log_tail(setup_log))
    cap_log(setup_log)
    write_json(output / "job.json", job_info)
    deadline = time.monotonic() + plan["shard_budget_minutes"]*60
    for task in tasks:
        folder = output / "tasks" / task["task_id"]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "result.json"
        params = folder / "parameters.json"
        path.unlink(missing_ok=True)
        params.unlink(missing_ok=True)
        log = folder / "worker.log"
        # Native executables/CSV can be large; keep them in work, not artifacts.
        scratch = work / "tasks" / task["task_id"]
        print(f'[{job_id}] {task["case"]} repeat {task["repeat"]}', flush=True)
        remaining = deadline-time.monotonic()
        if job_info["setup_status"] != "pass":
            result = empty_result(task, engine, "setup_error", job_info["setup_error"])
        elif remaining < 30:
            result = empty_result(task, engine, "budget_exceeded", "Shard wall budget exhausted; use smaller shards", "budget")
        else:
            try:
                if scratch.exists():
                    shutil.rmtree(scratch)
                scratch.mkdir(parents=True)
                clear_model_cache(engine, env, work)
                write_json(scratch / "task.json", task)
                task_env = dict(env)
                if engine == "httpstan":
                    task_env["BENCH_HTTPSTAN_CACHE"] = str(scratch / "httpstan-cache")
                    task_env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).parent / "bootstrap"), str(Path(__file__).parent.parent), env.get("PYTHONPATH", "")])
                proc = supervised([sys.executable, "-m", "stanbench.worker", "--task", scratch / "task.json", "--plan", plan_path,
                                   "--engine", engine, "--db", db, "--folder", scratch], log,
                                  min(remaining, task["settings"]["timeout_minutes"]*60), task_env)
                scratch_result = scratch / "result.json"
                result = read_json(scratch_result) if scratch_result.exists() else empty_result(task, engine, "crash", "Worker exited before first checkpoint", "launch")
                result.update(proc)
                if proc["timed_out"] or proc["exit_code"] != 0 or result["status"] == "running":
                    result["status"] = "timeout" if proc["timed_out"] else "crash"
                    result["error"] = f'Worker {result["status"]} during {result["stage"]}; exit code {proc["exit_code"]}'
                    if result["stage"] == "compile":
                        result["compile_status"] = "timeout" if proc["timed_out"] else "fail"
                    if result["stage"] == "sample":
                        result["sampling_status"] = "timeout" if proc["timed_out"] else "fail"
                if (scratch / "parameters.json").exists():
                    shutil.copyfile(scratch / "parameters.json", params)
                for chainlog in scratch.glob("chain-*.log"):
                    cap_log(chainlog)
                    shutil.copyfile(chainlog, folder / chainlog.name)
                # Preserve native compiler output for the rewritten engine on failures.
                if engine == "pystan2" and result["status"] in ("compile_error", "timeout", "crash"):
                    for i, p in enumerate(Path(env["PYSTAN_STAN_HOME"]).glob("pystan-poc/model-*/build.log")):
                        if i >= 3:
                            break
                        (folder / f"compiler-{i}.log").write_text(log_tail(p, 100000), encoding="utf-8")
            except Exception as exc:
                result = empty_result(task, engine, "supervisor_error", f"{type(exc).__name__}: {exc}", "supervisor")
        result.update(job_id=job_id, runner=job["runner"], run_id=plan["run_id"], run_attempt=plan["run_attempt"], finished_at=result.get("finished_at") or utc())
        if result.get("error"):
            result["log_tail"] = log_tail(log)
            if not result["log_tail"] and job_info.get("setup_log_tail"):
                result["log_tail"] = job_info["setup_log_tail"]
        cap_log(log)
        write_json(path, result)
        print(f'[{job_id}] {result["status"]} {result.get("process_wall_s", 0):.2f}s', flush=True)
        # No raw draws or large compiled model binaries in published artifacts.
        try:
            if scratch.exists():
                shutil.rmtree(scratch)
        except OSError as exc:
            print(f"Scratch cleanup warning: {exc}", flush=True)
    job_info["finished_at"] = utc()
    job_info["tasks_completed"] = len(tasks)
    write_json(output / "job.json", job_info)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True)
    p.add_argument("--job", required=True)
    p.add_argument("--work", default="work/shard")
    p.add_argument("--output", default="results/shard")
    args = p.parse_args()
    run_shard(args.plan, args.job, args.work, args.output)


if __name__ == "__main__":
    main()
