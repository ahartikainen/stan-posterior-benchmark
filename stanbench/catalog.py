"""Read the documented PosteriorDB on-disk format without a second client dependency."""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

from .common import read_json, sha256


def database_root(path):
    path = Path(path)
    return path / "posterior_database" if (path / "posterior_database").is_dir() else path


def zipped_json(path, name):
    with zipfile.ZipFile(path) as archive:
        candidates = [p for p in archive.namelist() if Path(p).name == name + ".json"]
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one {name}.json in {path}")
        with archive.open(candidates[0]) as f:
            return json.load(f)


def canonical(name):
    """Stan CSV dot indexing and PosteriorDB's one-based bracket indexing."""
    name = str(name).replace(" ", "")
    match = re.fullmatch(r"([A-Za-z_]\w*)((?:\.\d+)+)", name)
    return f"{match[1]}[{','.join(match[2][1:].split('.'))}]" if match else name


def reference_path(root, name):
    """PosteriorDB nests the actual reference archives under draws/draws."""
    return database_root(root) / "reference_posteriors" / "draws" / "draws" / f"{name}.json.zip"


def discover(root):
    root = database_root(root)
    if not (root / "posteriors").is_dir():
        raise ValueError(f"Not a PosteriorDB directory: {root}")
    cases = []
    for p in sorted((root / "posteriors").glob("*.json")):
        info = read_json(p)
        model, data = info["model_name"], info["data_name"]
        code = root / "models" / "stan" / f"{model}.stan"
        dat = root / "data" / "data" / f"{data}.json.zip"
        ref = info.get("reference_posterior_name")
        ref_path = reference_path(root, ref)
        dims = info.get("dimensions", info.get("dimension", {})) or {}
        dimension = sum(v for v in dims.values() if isinstance(v, int)) if isinstance(dims, dict) else None
        cases.append({"case": p.stem, "model": model, "dataset": data, "reference": ref,
                      "has_reference": bool(ref and ref_path.is_file()), "dimension": dimension,
                      "data_bytes": dat.stat().st_size if dat.exists() else None,
                      "source_sha256": sha256(code) if code.is_file() else None,
                      "data_sha256": sha256(dat) if dat.is_file() else None,
                      "reference_sha256": sha256(ref_path) if ref and ref_path.is_file() else None,
                      "keywords": info.get("keywords", []),
                      "references": info.get("references", []),
                      "available": code.is_file() and dat.is_file()})
    if not cases:
        raise ValueError("No posterior metadata found")
    return cases


def load_case(root, case):
    root = database_root(root)
    source = root / "models" / "stan" / f'{case["model"]}.stan'
    data = root / "data" / "data" / f'{case["dataset"]}.json.zip'
    for p, k in [(source, "source_sha256"), (data, "data_sha256")]:
        if sha256(p) != case[k]:
            raise ValueError(f"Manifest hash mismatch: {p}")
    return source, zipped_json(data, case["dataset"])


def load_reference(root, case):
    """Return scalar name -> (chain, draw) arrays, preserve real chain boundaries."""
    import numpy as np

    if not case["has_reference"]:
        return {}
    path = reference_path(root, case["reference"])
    if sha256(path) != case["reference_sha256"]:
        raise ValueError("Reference hash mismatch")
    value = zipped_json(path, case["reference"])
    # Canonical format: list of chain dictionaries, each value a scalar draw vector.
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        names = set(value[0])
        if any(set(chain) != names for chain in value):
            raise ValueError("Reference chain parameter names differ")
        out = {canonical(k): np.asarray([chain[k] for chain in value], dtype=float) for k in sorted(names)}
    elif isinstance(value, dict):
        # Also accept an explicitly parameter-keyed matrix or a single chain.
        out = {canonical(k): np.atleast_2d(np.asarray(v, dtype=float)) for k, v in value.items()}
    else:
        raise ValueError("Unsupported reference draw format")
    if len(out) != len(names if isinstance(value, list) else value):
        raise ValueError("Duplicate canonical reference parameter names")
    if not out or any(a.ndim != 2 or a.shape[1] < 4 for a in out.values()):
        raise ValueError("Reference arrays must have (chain, draw) shape")
    if len({a.shape for a in out.values()}) != 1:
        raise ValueError("Reference shapes differ")
    out = {k: a for k, a in out.items() if not k.endswith("__")}
    if not out or any(not np.isfinite(a).all() for a in out.values()):
        raise ValueError("Empty or nonfinite reference draws")
    return out
