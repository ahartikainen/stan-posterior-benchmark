"""Three explicit adapters. Draws are (chain, draw, scalar); no chain flattening."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .catalog import canonical
from .common import run, write_json


def normalize_draws(names, draws, chains, samples):
    import numpy as np

    names = [canonical(n) for n in names]
    a = np.asarray(draws)
    if a.shape != (chains, samples, len(names)):
        raise ValueError(f"Unexpected draw shape {a.shape}; expected {(chains, samples, len(names))}")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate scalar names after canonicalization")
    return {n: a[:, :, i] for i, n in enumerate(names)}


class PyStan2:
    def __init__(self):
        import pystan
        self.api = pystan
        if not pystan.__version__.startswith("2.") or not hasattr(pystan, "STAN_VERSION"):
            raise RuntimeError("Not the rewritten PyStan2 package")

    def compile(self, source, data, task, folder):
        # The supervisor cleared only model-specific caches. Common PCH/services remain.
        self.model = self.api.StanModel(file=str(source), build_jobs=task["settings"]["build_jobs"])

    def sample(self, data, task, folder):
        s = task["settings"]
        self.fit = self.model.sample(data, chains=s["chains"], parallel_chains=s["chains"],
                                     iter_warmup=s["warmup"], iter_sampling=s["draws"], seed=task["seed"],
                                     control={"adapt_delta": s["adapt_delta"], "max_treedepth": s["max_treedepth"]},
                                     save_warmup=False)
        return {}

    def extract(self, task):
        s = task["settings"]
        return normalize_draws(self.fit.column_names, self.fit.draws().transpose(1, 0, 2), s["chains"], s["draws"])


class HttpStan:
    def __init__(self):
        import stan
        import httpstan
        self.api = stan
        if not stan.__version__.startswith("3."):
            raise RuntimeError("Not the PyStan3 frontend")

    def compile(self, source, data, task, folder):
        code = source.read_text(encoding="utf-8")
        if re.search(r"(?m)^\s*#include\b", code):
            raise NotImplementedError("PyStan3 public build API does not expose an include path; source left unchanged")
        self.model = self.api.build(code, data=data, random_seed=task["seed"])

    def sample(self, data, task, folder):
        s = task["settings"]
        self.fit = self.model.sample(num_chains=s["chains"], num_warmup=s["warmup"], num_samples=s["draws"],
                                     delta=s["adapt_delta"], max_depth=s["max_treedepth"], save_warmup=False, refresh=0)
        return {}

    def extract(self, task):
        s = task["settings"]
        # Upstream Fit stores (scalar column, draw, chain). Explicitly validate layout.
        # Public to_frame()/__getitem__ flatten draws in draw-major order and can lose chain identity.
        names = (*self.fit.sample_and_sampler_param_names, *self.fit.constrained_param_names)
        return normalize_draws(names, self.fit._draws.transpose(2, 1, 0), s["chains"], s["draws"])


def cmdstan_args(executable, dat, csv, task, chain):
    s = task["settings"]
    return [str(executable), "sample", f'num_warmup={s["warmup"]}', f'num_samples={s["draws"]}', "save_warmup=0", "thin=1",
            "adapt", f'delta={s["adapt_delta"]}', "algorithm=hmc", "engine=nuts", f'max_depth={s["max_treedepth"]}', "metric=diag_e",
            f"id={chain}", "data", f"file={dat}", "random", f'seed={task["seed"]}', "output", f"file={csv}", "refresh=0", "sig_figs=18"]


def read_cmdstan_csv(path):
    import pandas as pd

    frame = pd.read_csv(path, comment="#", float_precision="round_trip")
    # Avoid pandas silently accepting an extra column/index or truncated malformed line.
    if not isinstance(frame.index, pd.RangeIndex) or frame.columns.duplicated().any():
        raise ValueError(f"Malformed CmdStan CSV {path}")
    return tuple(frame.columns), frame.to_numpy(dtype=float)


def cmdstan_internal_times(path):
    with Path(path).open("rb") as f:
        f.seek(max(0, Path(path).stat().st_size - 32768))
        text = f.read().decode("utf-8", errors="replace")
    result = {}
    for key in ("Warm-up", "Sampling", "Total"):
        m = re.search(rf"([0-9.eE+-]+)\s+seconds\s*\({key}\)", text)
        if m:
            result[key] = float(m[1])
    return result


class CmdStan:
    def __init__(self):
        self.root = Path(os.environ["BENCH_CMDSTAN_HOME"])
        # Native command-line implementation has no Python import phase.
        self.win = os.name == "nt"

    def compile(self, source, data, task, folder):
        # Use a unique relative Make target inside the native tree, like its tested examples.
        # Avoid a bare `model` target and do not pass include flags unless needed.
        if task.get("paired"):
            target = self.root / "benchmark_models" / folder.name / "bench_model.stan"
            target.parent.mkdir(parents=True, exist_ok=True)
        else:
            target = folder / "model.stan"
        if not task.get("reuse_model"):
            shutil.copyfile(source, target)
        self.exe = target.with_suffix(".exe" if self.win else "")
        self.dat = folder / "data.json"
        write_json(self.dat, data)
        jobs = task["settings"]["build_jobs"]
        if task.get("reuse_model") and self.exe.is_file():
            return
        includes = [f"--include-paths={source.parent}"] if re.search(r"(?m)^\s*#include\b", source.read_text(encoding="utf-8")) else []
        if self.win:
            cmd = [sys.executable, "scripts/windows_build.py", "model", str(target.relative_to(self.root)) if task.get("paired") else str(target), "--compiler", "clang-cl",
                   "--toolchain", os.environ["BENCH_CMDSTAN_TOOLCHAIN"], "--stanc-version", os.environ["STANC3_VERSION"],
                   *[f"--stanc-flag={flag}" for flag in includes], "-j", str(jobs)]
        else:
            cmd = ["make", f"-j{jobs}", f'CXX={os.environ["CXX"]}', f'STANC3_VERSION={os.environ["STANC3_VERSION"]}',
                   *[f"STANCFLAGS={flag}" for flag in includes], self.exe.relative_to(self.root).as_posix() if task.get("paired") else str(self.exe)]
        run(cmd, cwd=self.root)
        if not self.exe.is_file():
            raise RuntimeError("Missing model executable after compilation")

    def sample(self, data, task, folder):
        s = task["settings"]
        self.csvs = [folder / f"chain-{i}.csv" for i in range(1, s["chains"]+1)]
        def chain(item):
            i, csv = item
            with (folder / f"chain-{i}.log").open("w", encoding="utf-8") as log:
                subprocess.run(cmdstan_args(self.exe, self.dat, csv, task, i), cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
            return cmdstan_internal_times(csv)
        with ThreadPoolExecutor(max_workers=s["chains"]) as pool:
            timings = list(pool.map(chain, enumerate(self.csvs, 1)))
        return {"chain_internal_s": timings,
                "warmup_chain_max_s": max((x["Warm-up"] for x in timings), default=None) if all("Warm-up" in x for x in timings) else None,
                "sampling_chain_max_s": max((x["Sampling"] for x in timings), default=None) if all("Sampling" in x for x in timings) else None}

    def extract(self, task):
        import numpy as np
        s = task["settings"]
        output = [read_cmdstan_csv(p) for p in self.csvs]
        if any(names != output[0][0] for names, _ in output):
            raise ValueError("CmdStan chain headers differ")
        return normalize_draws(output[0][0], np.stack([a for _, a in output]), s["chains"], s["draws"])


ENGINES = {"pystan2": PyStan2, "httpstan": HttpStan, "cmdstan": CmdStan}
