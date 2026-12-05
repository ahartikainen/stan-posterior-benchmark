"""Shared small utilities; intentionally no numerical imports."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clean_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(v) for v in value]
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean_json(value), ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(cmd, cwd=None, env=None, capture=False, **kwargs):
    cmd = [str(x) for x in cmd]
    print("+", subprocess.list2cmdline(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, env=env, check=True, text=True, capture_output=capture, **kwargs)


def git(*args, cwd=None):
    return run(["git", *args], cwd=cwd, capture=True, timeout=600).stdout.strip()


def resolve_sources(sources):
    result = {}
    for key, spec in sources.items():
        url = f'https://github.com/{spec["repository"]}.git'
        ref = f'refs/heads/{spec["branch"]}'
        sha = spec.get("sha") or git("ls-remote", "--exit-code", url, ref).split()[0]
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise ValueError(f"Invalid source commit for {key}: {sha}")
        result[key] = {**spec, "url": url, "sha": sha}
    return result


def checkout(spec, path, *, submodules=False, sparse=None):
    """Fetch only the locked commit, never substitute a moving branch."""
    path = Path(path).resolve()
    if not (path / ".git").exists():
        path.mkdir(parents=True, exist_ok=True)
        git("init", cwd=path)
        git("remote", "add", "origin", spec["url"], cwd=path)
    if git("remote", "get-url", "origin", cwd=path) != spec["url"]:
        raise ValueError(f"Unexpected remote in {path}")
    # Disable platform-dependent EOL conversion before populating the worktree.
    git("config", "core.autocrlf", "false", cwd=path)
    git("config", "core.eol", "lf", cwd=path)
    if sparse:
        git("config", "remote.origin.promisor", "true", cwd=path)
        git("config", "remote.origin.partialclonefilter", "blob:none", cwd=path)
        git("sparse-checkout", "init", "--no-cone", cwd=path)
        run(["git", "sparse-checkout", "set", "--no-cone", "--stdin"], cwd=path, input="\n".join(sparse)+"\n", timeout=600)
    head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=path, capture_output=True, text=True)
    if head.returncode or head.stdout.strip() != spec["sha"]:
        for attempt in range(3):
            try:
                git("fetch", "--depth=1", *(["--filter=blob:none"] if sparse else []), "origin", spec["sha"], cwd=path)
                git("checkout", "--detach", spec["sha"], cwd=path)
                break
            except subprocess.SubprocessError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    if git("rev-parse", "HEAD", cwd=path) != spec["sha"]:
        raise RuntimeError(f"Checkout mismatch in {path}")
    if submodules:
        run(["git", "submodule", "update", "--init", "--recursive", "--depth=1", "--jobs", "2"], cwd=path, timeout=1800)
    return path


def stable_seed(base, name, repeat):
    # Same seed across implementations/OS; different replicates/cases.
    raw = hashlib.sha256(f"{base}:{name}:{repeat}".encode()).digest()
    return int.from_bytes(raw[:4], "little") % (2**31 - 2) + 1


def task_id(case, repeat):
    # Windows path length and arbitrary posterior names are not coupled.
    return hashlib.sha256(f"{case}:{repeat}".encode()).hexdigest()[:16]


def gh_output(name, value):
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{name}={json.dumps(value, separators=(',', ':'))}\n")
