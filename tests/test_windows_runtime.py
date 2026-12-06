"""Regression tests for the Git-for-Windows linker collision."""
import os
import shutil
from pathlib import Path

import pytest

from stanbench.setup_engine import httpstan_windows_runtime


def fake_tool(directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name + ".exe")
    path.write_bytes(b"mock executable")
    path.chmod(0o755)
    return path


@pytest.fixture
def runtime(tmp_path):
    msvc = tmp_path / "VS" / "MSVC" / "14.44"
    bin_dir = msvc / "bin" / "HostX64" / "x64"
    clang = fake_tool(tmp_path / "VS" / "LLVM" / "bin", "clang-cl")
    tools = {name: str(fake_tool(bin_dir, name)) for name in ("cl", "link", "lib")}
    tools["clang-cl"] = str(clang)
    wrong = fake_tool(tmp_path / "Git" / "usr" / "bin", "link")
    tested = dict(tools=tools, VCToolsInstallDir=str(msvc), WindowsSDKVersion="10.0.26100.0\\")
    env = dict(PATH=os.pathsep.join([str(wrong.parent), str(bin_dir), str(clang.parent)]),
               INCLUDE="headers", LIB="libraries", VCTOOLSINSTALLDIR=str(msvc),
               WINDOWSSDKVERSION="10.0.26100.0\\", PYTHONPATH="benchmark",
               HTTPSTAN_TOOLCHAIN_DIR="stale portable installation")
    return env, tested, wrong


def test_git_link_is_replaced_and_worker_environment_is_preserved(runtime):
    env, tested, wrong = runtime
    before = env.copy()
    assert Path(shutil.which("link.exe", path=env["PATH"])).resolve() == wrong.resolve()

    def activate(family, clean):
        assert family == "clang-cl"
        assert "HTTPSTAN_TOOLCHAIN_DIR" not in clean
        return dict(clean, VIRTUAL_ENV="benchmark-env")

    tools = httpstan_windows_runtime(env, tested, activate)
    assert Path(shutil.which("link.exe", path=env["PATH"])).resolve() == Path(tested["tools"]["link"]).resolve()
    assert tools["link"] == str(Path(tested["tools"]["link"]).resolve())
    assert env["PYTHONPATH"] == "benchmark"
    assert env["VIRTUAL_ENV"] == "benchmark-env"
    assert "HTTPSTAN_TOOLCHAIN_DIR" not in env
    # Mirror the setup subprocess's environment-delta contract.
    worker = {k: v for k, v in before.items() if k in env}
    worker.update({k: v for k, v in env.items() if before.get(k) != v})
    assert worker == env
    assert Path(shutil.which("link.exe", path=worker["PATH"])).resolve() == Path(tools["link"])
    assert before["PATH"].split(os.pathsep)[0] == str(wrong.parent)


def test_reject_linker_outside_msvc(runtime):
    env, tested, wrong = runtime
    tested["tools"]["link"] = str(wrong)
    before = env.copy()
    with pytest.raises(RuntimeError, match="not inside the MSVC toolchain"):
        httpstan_windows_runtime(env, tested, lambda family, clean: clean)
    assert env == before


def test_reject_changed_sdk(runtime):
    env, tested, _ = runtime
    with pytest.raises(RuntimeError, match="SDK differs"):
        httpstan_windows_runtime(env, tested, lambda family, clean: dict(clean, WINDOWSSDKVERSION="other"))
