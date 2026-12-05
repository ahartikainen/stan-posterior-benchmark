"""Install the exact locked source branches in an isolated job environment."""
from __future__ import annotations

import importlib.metadata
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .common import checkout, git, read_json, run, sha256, write_json


def version_command(cmd):
    try:
        return run(cmd, capture=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def make_var(path, name):
    match = re.search(rf"(?m)^{name}\s*:?=\s*([^\s#]+)", path.read_text(encoding="utf-8"))
    return match[1] if match else None


def header_version(path, prefix):
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    parts = [re.search(rf'#define\s+{prefix}_{part}_VERSION\s+"?(\d+)', text) for part in ("MAJOR", "MINOR", "PATCH")]
    if all(parts):
        return ".".join(m[1] for m in parts)
    # Stan headers also use STAN_MAJOR rather than STAN_MAJOR_VERSION.
    parts = [re.search(rf'#define\s+{prefix}_{part}\s+"?(\d+)', text) for part in ("MAJOR", "MINOR", "PATCH")]
    return ".".join(m[1] for m in parts) if all(parts) else None


def compiler_info(env):
    if os.name == "nt":
        return {"compiler": "clang-cl", "compiler_version": version_command(["clang-cl", "--version"]),
                "sdk_version": env.get("WindowsSDKVersion"), "msvc_version": env.get("VCToolsVersion")}
    cxx = env["CXX"]
    return {"compiler": cxx, "compiler_version": version_command([cxx, "--version"])}


def prepare_engine(plan, engine, work, jobs, env):
    """Return metadata and environment. Only this engine is installed."""
    work = Path(work).resolve()
    py = sys.executable
    win = os.name == "nt"
    portable = win and plan["windows_profile"] == "portable"
    if portable and os.getenv("BENCH_ACCEPT_MSVC_LICENSE", "").lower() != "yes":
        raise RuntimeError("Portable MSVC downloads require BENCH_ACCEPT_MSVC_LICENSE=yes after reviewing terms")
    if not win:
        env.update(CC="clang" if sys.platform == "darwin" else "gcc", CXX="clang++" if sys.platform == "darwin" else "g++")
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", STAN_NUM_THREADS="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    # All pip commands use the benchmark venv's interpreter, not a global installation.
    def pip(*args, cwd=None):
        run([py, "-m", "pip", *args], cwd=cwd, env=env, timeout=3600)

    start = time.perf_counter()
    source = checkout(plan["sources"][engine], work / engine, submodules=engine == "cmdstan")
    checkout_s = time.perf_counter() - start
    start = time.perf_counter()
    exe = ".exe" if win else ""
    details = {}
    if engine == "pystan2":
        if win:
            profile = ("portable" if portable else "official") + "-clang-cl"
            env["PYSTAN_WINDOWS_PROFILE"] = profile
            if portable:
                env["PYSTAN_TOOLCHAIN_DIR"] = str(work / "tools")
                run([py, "pystan/_toolchain.py", "--profile", profile, "--install", "--accept-license"], cwd=source, env=env, timeout=3600)
            pip("install", "ninja")
            run([py, "pystan/_toolchain.py", "--profile", profile, "--", py, "-m", "pip", "install", "."], cwd=source, env=env, timeout=3600)
        else:
            env["PYSTAN_CXX"] = env["CXX"]
            pip("install", ".", cwd=source)
        env["PYSTAN_STAN_HOME"] = str(work / "stanhome")
        install_s = time.perf_counter() - start
        start = time.perf_counter()
        run([py, "-m", "pystan", "install", "--jobs", str(jobs)], env=env, timeout=7200)
        home = Path(env["PYSTAN_STAN_HOME"])
        details.update(stan_version=header_version(home / "stan/src/stan/version.hpp", "STAN"),
                       math_version=header_version(home / "stan/lib/stan_math/stan/math/version.hpp", "STAN_MATH"),
                       package_version=importlib.metadata.version("pystan"),
                       stanc_version=version_command([home / "bin" / f"stanc{exe}", "--version"]),
                       stanc_sha256=sha256(home / "bin" / f"stanc{exe}"))
    elif engine == "httpstan":
        # httpstan's wheel is built first; the matching frontend must not pull a stock backend.
        frontend = checkout(plan["sources"]["pystan3"], work / "pystan3")
        pip("install", "poetry~=1.8.0", "setuptools<81")
        if win:
            env.update(DISTUTILS_USE_SDK="1", MSSDK="1")
            run([py, "scripts/build_windows.py", "all", "--compiler", "clang-cl"], cwd=source, env=env, timeout=7200)
        else:
            # httpstan's makefile invokes python3; the active venv precedes system Python.
            # Its nested library builds share outputs; serial make avoids racing them.
            run(["make", "-j1", f'CXX={env["CXX"]}'], cwd=source, env=env, timeout=7200)
        run([py, "-m", "poetry", "build", "-f", "wheel"], cwd=source, env=env, timeout=3600)
        wheels = sorted((source / "dist").glob("httpstan-*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"Expected a single httpstan wheel, got {wheels}")
        # Install both together; normal dependency solving proves frontend/backend compatibility.
        pip("install", str(wheels[0]), str(frontend))
        install_s = time.perf_counter() - start
        start = time.perf_counter()
        if portable:
            env["HTTPSTAN_TOOLCHAIN_DIR"] = str(work / "tools")
            run([py, "-m", "httpstan", "install", "portable", "--accept-license"], env=env, timeout=3600)
        details.update(stan_version=make_var(source / "Makefile", "STAN_VERSION"), math_version=make_var(source / "Makefile", "MATH_VERSION"),
                       package_version=importlib.metadata.version("pystan"), httpstan_version=importlib.metadata.version("httpstan"),
                       httpstan_wheel_sha256=sha256(wheels[0]), stanc_version=version_command([source / "httpstan" / f"stanc{exe}", "--version"]),
                       stanc_sha256=sha256(source / "httpstan" / f"stanc{exe}"))
        if win:
            details["httpstan_build"] = read_json(source / "httpstan/windows-build.json")
    elif engine == "cmdstan":
        install_s = time.perf_counter() - start
        start = time.perf_counter()
        version = make_var(source / "makefile", "CMDSTAN_VERSION")
        # Deliberately pin the release tag; never silently use the moving nightly.
        if not version or not re.fullmatch(r"\d+\.\d+\.\d+", version):
            raise RuntimeError("Set an explicit stanc release tag for a non-release CmdStan version")
        stanc_tag = "v" + version
        env.update(BENCH_CMDSTAN_HOME=str(source), STANC3_VERSION=stanc_tag,
                   BENCH_CMDSTAN_TOOLCHAIN=plan["windows_profile"])
        if win:
            if portable:
                env["CMDSTAN_TOOLCHAIN_DIR"] = str(work / "tools")
                env["CMDSTAN_ACCEPT_MSVC_LICENSE"] = "yes"
            run([py, "scripts/windows_build.py", "build", "--compiler", "clang-cl", "--toolchain", plan["windows_profile"], "--stanc-version", stanc_tag, "-j", str(jobs)], cwd=source, env=env, timeout=7200)
        else:
            run(["make", f"-j{jobs}", f'CXX={env["CXX"]}', f"STANC3_VERSION={stanc_tag}", "build"], cwd=source, env=env, timeout=7200)
        details.update(package_version=version, stan_version=header_version(source / "stan/src/stan/version.hpp", "STAN"),
                       math_version=header_version(source / "stan/lib/stan_math/stan/math/version.hpp", "STAN_MATH"),
                       stan_sha=git("rev-parse", "HEAD", cwd=source / "stan"),
                       math_sha=git("rev-parse", "HEAD", cwd=source / "stan/lib/stan_math"),
                       stanc_version=version_command([source / "bin" / f"stanc{exe}", "--version"]),
                       stanc_sha256=sha256(source / "bin" / f"stanc{exe}"))
    else:
        raise ValueError(f"Unknown engine {engine}")
    prepare_s = time.perf_counter() - start
    details.update(compiler_info(env), source_checkout_s=checkout_s, install_s=install_s, prepare_s=prepare_s,
                   source_commit=git("rev-parse", "HEAD", cwd=source), windows_profile=plan["windows_profile"] if win else None)
    if portable:
        clang = work / "tools/llvm/bin/clang-cl.exe"
        if clang.is_file():
            details["model_compiler_version"] = version_command([clang, "--version"])
    # Avoid falsely attributing installed package timing to the wrong fork.
    if details["source_commit"] != plan["sources"][engine]["sha"]:
        raise RuntimeError("Wrong source revision")
    # Poetry's tools can bring conflicting transitive requirements; run pip check and record.
    check = subprocess.run([py, "-m", "pip", "check"], env=env, capture_output=True, text=True)
    details["pip_check"] = (check.stdout + check.stderr).strip()
    details["packages"] = sorted(f'{d.metadata.get("Name", "?")}=={d.version}' for d in importlib.metadata.distributions())
    return details


def main():
    import argparse
    import traceback

    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True)
    p.add_argument("--engine", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    env = os.environ.copy()
    started = time.perf_counter()
    try:
        plan = read_json(args.plan)
        details = prepare_engine(plan, args.engine, args.work, plan.get("build_jobs", 2), env)
        write_json(args.output, {"ok": True, "details": details, "setup_s": time.perf_counter()-started,
                                 "environment": {k: v for k, v in env.items() if os.environ.get(k) != v}})
    except Exception as exc:
        traceback.print_exc()
        write_json(args.output, {"ok": False, "error": f"{type(exc).__name__}: {exc}", "setup_s": time.perf_counter()-started})
        raise


if __name__ == "__main__":
    main()
