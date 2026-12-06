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
from .stanc_lock import install_locked_stanc, verify_asset


def version_command(cmd, env=None):
    try:
        return run(cmd, capture=True, timeout=30, env=env).stdout.strip()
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
        return {"compiler": "clang-cl", "compiler_version": version_command(["clang-cl", "--version"], env),
                "sdk_version": env.get("WINDOWSSDKVERSION") or env.get("WindowsSDKVersion"),
                "msvc_version": env.get("VCTOOLSVERSION") or env.get("VCToolsVersion")}
    cxx = env["CXX"]
    return {"compiler": cxx, "compiler_version": version_command([cxx, "--version"], env)}


def httpstan_windows_runtime(env, tested, activate):
    """Reuse the wheel CI's verified tools in the benchmark worker environment.

    Git Bash may put its POSIX link.exe before MSVC on PATH, even when
    INCLUDE and LIB are set. httpstan trusts such a partially activated
    environment. Re-activate using the fork's own helper, then prioritize
    and check the exact tools used for the successful wheel build.
    """
    clean = {key.upper(): value for key, value in env.items()}
    # The paired Windows profile is explicitly the installed toolchain.
    for key in ("HTTPSTAN_TOOLCHAIN_DIR", "HTTPSTAN_WINDOWS_CXX"):
        clean.pop(key, None)
    activated = activate("clang-cl", clean)
    if not activated.get("INCLUDE") or not activated.get("LIB"):
        raise RuntimeError("httpstan runtime activation did not supply INCLUDE and LIB")
    msvc = Path(tested["VCToolsInstallDir"]).resolve(strict=True)
    if Path(activated["VCTOOLSINSTALLDIR"]).resolve(strict=True) != msvc:
        raise RuntimeError("httpstan runtime MSVC differs from the wheel build")
    if activated.get("WINDOWSSDKVERSION", "").rstrip("\\/") != tested["WindowsSDKVersion"].rstrip("\\/"):
        raise RuntimeError("httpstan runtime SDK differs from the wheel build")
    tools = {name: Path(tested["tools"][name]).resolve(strict=True)
             for name in ("clang-cl", "cl", "link", "lib")}
    for name in ("cl", "link", "lib"):
        if not tools[name].is_file() or not tools[name].is_relative_to(msvc):
            raise RuntimeError(f"httpstan wheel CI {name}.exe is not inside the MSVC toolchain: {tools[name]}")
    if not tools["clang-cl"].is_file():
        raise RuntimeError("httpstan wheel CI clang-cl.exe is missing")
    directories = list(dict.fromkeys(str(path.parent) for path in tools.values()))
    activated["PATH"] = os.pathsep.join([*directories, activated["PATH"]])
    for name, expected in tools.items():
        found = shutil.which(name + ".exe", path=activated["PATH"])
        if not found or Path(found).resolve() != expected:
            raise RuntimeError(f"httpstan runtime {name}.exe resolved to {found}; expected {expected}")
    # setup_engine.main serializes these environment changes for the paired
    # runner. Do not mutate the controller or another engine's environment.
    env.clear()
    env.update(activated)
    return {name: str(path) for name, path in tools.items()}


def prepare_engine(plan, engine, work, jobs, env, plan_directory=None):
    """Return metadata and environment. Only this engine is installed."""
    work = Path(work).resolve()
    py = sys.executable
    win = os.name == "nt"
    portable = win and plan["windows_profile"] == "portable"
    if portable and os.getenv("BENCH_ACCEPT_MSVC_LICENSE", "").lower() != "yes":
        raise RuntimeError("Portable MSVC downloads require BENCH_ACCEPT_MSVC_LICENSE=yes after reviewing terms")
    if not win:
        env.update(CC="clang" if sys.platform == "darwin" else "gcc", CXX="clang++" if sys.platform == "darwin" else "g++")
    env["PYTHONUTF8"] = "1"
    if plan.get("paired") and win:
        for name in ("CL", "_CL_", "LINK", "_LINK_", "CC", "CXX", "CFLAGS", "CXXFLAGS", "LDFLAGS"):
            env.pop(name, None)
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
        if plan.get("paired"):
            env["PYSTAN_OPT_LEVEL"] = "2"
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
        if win and plan.get("paired"):
            # Run the fork's tested stage-by-stage build, wheel validation and runtime smoke.
            # Its own helper activates the same installed clang-cl/SDK independently.
            run([py, "-u", "scripts/windows_ci.py", "--profile", "official-clang", "--through", "smoke"], cwd=source, env=env, timeout=7200)
        elif win:
            env.update(DISTUTILS_USE_SDK="1", MSSDK="1")
            run([py, "scripts/build_windows.py", "all", "--compiler", "clang-cl"], cwd=source, env=env, timeout=7200)
        else:
            # httpstan's makefile invokes python3; the active venv precedes system Python.
            # Its nested library builds share outputs; serial make avoids racing them.
            run(["make", f"-j{jobs}" if plan.get("paired") else "-j1"], cwd=source, env=env, timeout=7200)
        if not (win and plan.get("paired")):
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
            if plan.get("paired"):
                from httpstan._toolchain import official_environment

                tested = read_json(source / "windows-logs/toolchain.json")
                details["runtime_tools"] = httpstan_windows_runtime(env, tested, official_environment)
                print(f'httpstan verified runtime linker: {details["runtime_tools"]["link"]}', flush=True)
    elif engine == "cmdstan":
        install_s = time.perf_counter() - start
        start = time.perf_counter()
        version = make_var(source / "makefile", "CMDSTAN_VERSION")
        # The source branch uses development headers. Its tested nightly tag
        # must not be inferred from CMDSTAN_VERSION (the last release number).
        if plan_directory is None:
            raise RuntimeError("CmdStan setup requires the immutable plan directory")
        stanc_tag, locked_asset = install_locked_stanc(plan, plan_directory, source)
        for name in ("STANC3", "STANC3_TEST_BIN_URL"):
            env.pop(name, None)
        env.update(BENCH_CMDSTAN_HOME=str(source), STANC3_VERSION=stanc_tag,
                   BENCH_CMDSTAN_TOOLCHAIN=plan["windows_profile"])
        if win:
            if portable:
                env["CMDSTAN_TOOLCHAIN_DIR"] = str(work / "tools")
                env["CMDSTAN_ACCEPT_MSVC_LICENSE"] = "yes"
            run([py, "scripts/windows_build.py", "build", "--compiler", "clang-cl", "--toolchain", plan["windows_profile"], "--stanc-version", stanc_tag, "-j", str(jobs)], cwd=source, env=env, timeout=7200)
        else:
            run(["make", f"-j{jobs}", f'CXX={env["CXX"]}', f"STANC3_VERSION={stanc_tag}", "build"], cwd=source, env=env, timeout=7200)
        verify_asset(source / "bin" / f"stanc{exe}", locked_asset)
        if plan.get("paired"):
            if win:
                # Native helper follows the fork's tested example target convention.
                run([py, "scripts/windows_build.py", "model", "examples/bernoulli/bernoulli.stan", "--compiler", "clang-cl", "--toolchain", plan["windows_profile"], "--stanc-version", stanc_tag, "-j", str(jobs)], cwd=source, env=env, timeout=1800)
                for dll in (source / "stan/lib/stan_math/lib").rglob("tbb.dll"):
                    env["PATH"] = str(dll.parent) + os.pathsep + env["PATH"]
            else:
                run(["make", f"-j{jobs}", f'CXX={env["CXX"]}', f"STANC3_VERSION={stanc_tag}", "examples/bernoulli/bernoulli"], cwd=source, env=env, timeout=1800)
                details["compile_info"] = version_command(["make", "-s", "-C", source, f'CXX={env["CXX"]}', "compile_info"], env)
        if plan.get("paired"):
            example = source / "examples" / "bernoulli"
            chain = work / "bernoulli-check.csv"
            run([example / f"bernoulli{exe}", "sample", "num_samples=100", "num_warmup=100", "data", f"file={example / 'bernoulli.data.json'}", "random", "seed=12345", "id=1", "output", f"file={chain}", "refresh=0"], cwd=source, env=env, timeout=120)
            if not chain.is_file():
                raise RuntimeError("Native CmdStan example did not produce draws")
        verify_asset(source / "bin" / f"stanc{exe}", locked_asset)
        details.update(stanc_release_tag=stanc_tag, stanc_asset_id=locked_asset["id"],
                       package_version=version, stan_version=header_version(source / "stan/src/stan/version.hpp", "STAN"),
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
    details["compiler_path"] = shutil.which(details["compiler"], path=env.get("PATH"))
    details["python_executable"] = sys.executable
    details["build_jobs"] = jobs
    details["compiler_environment"] = {k: env[k] for k in ("CC", "CXX", "CFLAGS", "CXXFLAGS", "LDFLAGS", "PYSTAN_OPT_LEVEL", "PYSTAN_CXX", "PYSTAN_WINDOWS_PROFILE", "STAN_NUM_THREADS") if k in env}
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
        details = prepare_engine(plan, args.engine, args.work, plan.get("build_jobs", 2), env,
                                 Path(args.plan).resolve().parent)
        write_json(args.output, {"ok": True, "details": details, "setup_s": time.perf_counter()-started,
                                 "environment": {k: v for k, v in env.items() if os.environ.get(k) != v},
                                 "removed_environment": sorted(set(os.environ) - set(env))})
    except Exception as exc:
        traceback.print_exc()
        write_json(args.output, {"ok": False, "error": f"{type(exc).__name__}: {exc}", "setup_s": time.perf_counter()-started})
        raise


if __name__ == "__main__":
    main()
