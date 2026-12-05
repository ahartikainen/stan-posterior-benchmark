"""Freeze CmdStan's selected stanc3 release assets in the immutable run plan.

The development CmdStan fork follows nightly stanc3, not the compiler from the
last numbered release. Never resolve a moving tag independently on each runner.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import tempfile
from pathlib import Path

import requests

from .artifacts import check_api, retry
from .common import sha256

REPOSITORY = "stan-dev/stanc3"
ASSETS = {"Linux": "linux-stanc", "Darwin": "mac-stanc", "Windows": "windows-stanc"}
BUNDLE = "cmdstan-stanc"


def valid_tag(tag):
    if not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", tag) or tag in (".", ".."):
        raise ValueError(f"Invalid stanc3 release tag: {tag!r}")
    return tag


def release_snapshot(tag):
    """Fetch one release's asset IDs and metadata through the GitHub API."""
    tag = valid_tag(tag)
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if os.getenv("GH_TOKEN"):
        headers["Authorization"] = f'Bearer {os.environ["GH_TOKEN"]}'
    url = f"https://api.github.com/repos/{REPOSITORY}/releases/tags/{tag}"

    def operation():
        with requests.get(url, headers=headers, timeout=(20, 90), allow_redirects=False) as response:
            check_api(response)
            if response.status_code != 200:
                raise RuntimeError(f"Unexpected stanc3 metadata status: {response.status_code}")
            return response.json()

    release = retry(f"stanc3 {tag} metadata", operation)
    if release["tag_name"] != tag or release.get("draft"):
        raise RuntimeError(f"Unexpected stanc3 release for {tag}")
    assets = {}
    for name in ASSETS.values():
        matches = [a for a in release["assets"] if a["name"] == name and a.get("state") == "uploaded"]
        if len(matches) != 1 or matches[0]["size"] <= 0:
            raise RuntimeError(f"stanc3 {tag} has no unique uploaded {name} binary")
        asset = matches[0]
        assets[name] = {k: asset.get(k) for k in ("id", "size", "digest", "updated_at")}
    return {"repository": REPOSITORY, "tag": tag, "release_id": release["id"],
            "target_commitish": release.get("target_commitish"), "published_at": release.get("published_at"),
            "assets": assets}


def download_asset(tag, name, target):
    """Download public release bytes without forwarding an API token."""
    url = f"https://github.com/{REPOSITORY}/releases/download/{valid_tag(tag)}/{name}"

    def operation():
        with requests.get(url, stream=True, timeout=(20, 120)) as response:
            check_api(response)
            if response.status_code != 200:
                raise RuntimeError(f"Unexpected stanc3 download status: {response.status_code}")
            with target.open("wb") as stream:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    stream.write(chunk)

    retry(f"stanc3 {name}", operation)


def verify_asset(path, asset):
    """Check the frozen byte count and hash before passing a binary to a compiler."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size != asset["size"] or sha256(path) != asset["sha256"]:
        raise RuntimeError(f"Locked stanc3 binary missing or corrupt: {path}")


def lock_release(tag, directory):
    """Stage all three assets, verify the release did not change, then publish the bundle."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = release_snapshot(tag)
    with tempfile.TemporaryDirectory(prefix="stanc-lock-", dir=directory) as tmp:
        staging = Path(tmp) / BUNDLE
        staging.mkdir()
        locked = {}
        for name, metadata in snapshot["assets"].items():
            target = staging / name
            download_asset(tag, name, target)
            digest = sha256(target)
            if target.stat().st_size != metadata["size"] or (
                metadata.get("digest") and metadata["digest"] != "sha256:" + digest
            ):
                raise RuntimeError(f"stanc3 release asset size or SHA-256 mismatch: {name}")
            locked[name] = {**metadata, "sha256": digest}
        if release_snapshot(tag) != snapshot:
            raise RuntimeError(f"stanc3 {tag} changed while locking binaries; start a new benchmark run")
        # Never replace the compiler bundle for an existing local run plan.
        staging.rename(directory / BUNDLE)
    return {**snapshot, "assets": locked}


def install_locked_stanc(plan, plan_directory, source, system=None):
    """Seed the exact locations consumed by the fork's Unix and Windows builds."""
    system = system or platform.system()
    if system not in ASSETS:
        raise RuntimeError(f"No locked stanc3 binary for {system}")
    lock = plan.get("cmdstan_stanc")
    if not lock or lock.get("repository") != REPOSITORY:
        raise RuntimeError("Run plan has no locked CmdStan compiler; create a new plan")
    tag = valid_tag(lock["tag"])
    name = ASSETS[system]
    asset = lock["assets"][name]
    binary = Path(plan_directory) / BUNDLE / name
    verify_asset(binary, asset)
    source = Path(source)
    # Unix make/stanc accepts bin/<os>-stanc as a local release asset. The native
    # Windows helper accepts bin/windows-stanc for nightly, otherwise its cached
    # release download. Seed both Windows locations to avoid network fallback.
    paths = [source / "bin" / name]
    if system == "Windows":
        paths.append(source / "build" / "windows" / "downloads" / f"stanc-{tag}.exe")
    else:
        paths.append(source / "bin" / "stanc")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(binary, path)
        if system != "Windows":
            path.chmod(0o755)
        verify_asset(path, asset)
    return tag, asset
