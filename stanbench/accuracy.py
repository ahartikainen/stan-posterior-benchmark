"""ArviZ chain-aware summaries and Monte Carlo uncertainty-aware validation."""
from __future__ import annotations

import math
import warnings

import numpy as np


def az_vector(az, tree, name, **kwargs):
    """Modern ArviZ returns a DataTree; flatten the single vector variable."""
    result = getattr(az, name)(tree, **kwargs)
    if hasattr(result, "dataset"):
        result = result.dataset
    return np.asarray(result["value"].values, dtype=float)


def summarize(draws, *, reference=False, batch_size=128):
    """Compute unrounded scalar summaries. NaNs, constants and missing diagnostics are explicit."""
    import arviz as az

    out = {}
    names = sorted(draws)
    for i in range(0, len(names), batch_size):
        batch = names[i:i+batch_size]
        a = np.stack([draws[n] for n in batch], axis=-1).astype(float, copy=False)
        if a.ndim != 3 or min(a.shape[:2]) < 1:
            raise ValueError(f"Expected chain x draw x scalar, got {a.shape}")
        finite = np.isfinite(a).all(axis=(0, 1))
        for j, name in enumerate(batch):
            v = a[:, :, j]
            out[name] = {"finite": bool(finite[j]), "chains": a.shape[0], "draws": a.shape[1]}
            if not finite[j]:
                continue
            q05, q50, q95 = np.quantile(v, [0.05, 0.5, 0.95])
            out[name].update(mean=float(v.mean()), sd=float(v.std(ddof=1)), q05=float(q05), q50=float(q50), q95=float(q95),
                             constant=bool(np.all(v == v.flat[0])))
        active = [j for j, n in enumerate(batch) if finite[j] and not out[n]["constant"]]
        # For constant quantities, numerical ESS/Rhat have no meaning; do not fabricate them.
        for j in [j for j in range(len(batch)) if finite[j] and out[batch[j]]["constant"]]:
            out[batch[j]].update(mcse_mean=0.0, mcse_sd=0.0)
        if not active:
            continue
        tree = az.from_dict({"posterior": {"value": a[:, :, active]}}, dims={"value": ["scalar"]})
        calls = [("ess_bulk", "ess", {"method": "bulk"}), ("ess_tail", "ess", {"method": "tail"}),
                 ("mcse_mean", "mcse", {"method": "mean"}), ("mcse_sd", "mcse", {"method": "sd"})]
        if a.shape[0] >= 2:
            calls.append(("rhat", "rhat", {"method": "rank"}))
        for field, func, kwargs in calls:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                vals = az_vector(az, tree, func, **kwargs)
            if vals.shape != (len(active),):
                raise ValueError(f"ArviZ returned unexpected shape for {field}: {vals.shape}")
            for j, val in zip(active, vals, strict=True):
                out[batch[j]][field] = float(val) if np.isfinite(val) else None
    return out


def holm_rejected(pvalues, alpha):
    """Holm step-down familywise error correction, valid under arbitrary dependence."""
    out = set()
    n = len(pvalues)
    for i, (key, p) in enumerate(sorted(pvalues.items(), key=lambda item: (item[1], item[0]))):
        if p > alpha / (n-i):
            break
        out.add(key)
    return out


def valid(v):
    return isinstance(v, (float, int)) and math.isfinite(v)


def comparison(actual, ref, threshold, *, independent=True):
    """Marginal location, scale and quantile comparison. Not an equivalence or joint-distribution test."""
    rows = {}
    pvalues = {}
    missing = sorted(set(ref) - set(actual))
    for n in sorted(set(ref) & set(actual)):
        a, b = actual[n], ref[n]
        row = rows[n] = {"parameter": n, "issues": [], "mean_effect": None, "sd_effect": None, "quantile_effect": None}
        if not (a.get("finite") and b.get("finite")):
            row["issues"].append("nonfinite")
            continue
        scale = b["sd"]
        if scale <= 0:
            row["issues"].extend([] if a["constant"] and math.isclose(a["mean"], b["mean"], rel_tol=1e-10, abs_tol=1e-12) else ["constant_mismatch"])
            continue
        row["quantile_effect"] = max(abs(a[q]-b[q])/scale for q in ("q05", "q50", "q95"))
        for stat in ("mean", "sd"):
            effect = abs(a[stat]-b[stat]) / scale
            row[f"{stat}_effect"] = effect
            errors = [a.get(f"mcse_{stat}"), b.get(f"mcse_{stat}")]
            if not all(valid(x) and x >= 0 for x in errors):
                row["issues"].append(f"missing_mcse_{stat}")
                continue
            # Peer runs reuse the same RNG seed; unknown covariance is not assumed zero.
            # The sum of SEs bounds the combined SE (conservative), versus independent reference quadrature.
            se = math.hypot(*errors) if independent else sum(errors)
            z = abs(a[stat]-b[stat])/se if se else (0.0 if a[stat] == b[stat] else math.inf)
            p = math.erfc(z / math.sqrt(2))
            row.update({f"{stat}_z": z, f"{stat}_p": p})
            pvalues[(n, stat)] = p
        if row["quantile_effect"] > threshold["quantile_effect"]:
            row["issues"].append("quantile_warning")
    rejected = holm_rejected(pvalues, threshold["alpha"])
    for (n, stat), p in pvalues.items():
        row = rows[n]
        row[f"{stat}_holm_reject"] = (n, stat) in rejected
        if (n, stat) in rejected and row[f"{stat}_effect"] > threshold[f"{stat}_effect"]:
            row["issues"].append(f"{stat}_mismatch")
    failures = [n for n, r in rows.items() if any(x in ("nonfinite", "constant_mismatch", "mean_mismatch", "sd_mismatch") for x in r["issues"])]
    warnings_ = [n for n, r in rows.items() if any(x.startswith("missing_mcse") or x == "quantile_warning" for x in r["issues"])]
    def maximum(key):
        return max((r[key] for r in rows.values() if valid(r.get(key))), default=None)
    return {"status": "mismatch" if failures or missing else "warning" if warnings_ else "pass" if rows else "unavailable",
            "compared": len(rows), "missing": missing, "failed_parameters": failures, "warning_parameters": warnings_,
            "max_mean_effect": maximum("mean_effect"), "max_sd_effect": maximum("sd_effect"), "max_quantile_effect": maximum("quantile_effect"), "rows": rows}


def diagnose(draws, summary, settings, threshold):
    """Check HMC sampler diagnostics independently of reference agreement."""
    import arviz as az

    issues = []
    n = settings["chains"] * settings["draws"]
    active = [r for r in summary.values() if r.get("finite") and not r.get("constant")]
    nonfinite = [k for k, r in summary.items() if not r["finite"]]
    if nonfinite:
        issues.append("nonfinite posterior draws")
    if not active:
        issues.append("no nonconstant parameter diagnostics")
    def extrema(key, fn):
        return fn((r[key] for r in active if valid(r.get(key))), default=None)
    rhat, ess_bulk, ess_tail = extrema("rhat", max), extrema("ess_bulk", min), extrema("ess_tail", min)
    bad_rhat = sum(not valid(r.get("rhat")) or r["rhat"] > threshold["rhat"] for r in active)
    bad_ess = sum(any(not valid(r.get(k)) or r[k] < threshold["ess"] for k in ("ess_bulk", "ess_tail")) for r in active)
    if bad_rhat:
        issues.append(f"{bad_rhat} scalar Rhat failures")
    if bad_ess:
        issues.append(f"{bad_ess} scalar ESS failures")
    def sampler_stat(key):
        a = draws.get(key)
        return a if a is not None and np.isfinite(a).all() and a.shape == (settings["chains"], settings["draws"]) else None
    divergence = sampler_stat("divergent__")
    depth = sampler_stat("treedepth__")
    energy = sampler_stat("energy__")
    divergences = int(np.count_nonzero(divergence)) if divergence is not None else None
    depth_hits = int(np.count_nonzero(depth >= settings["max_treedepth"])) if depth is not None else None
    bfmi = None
    if energy is not None:
        # ArviZ array API returns one value per chain.
        bf = np.asarray(az.bfmi(energy))
        if bf.shape == (settings["chains"],) and np.isfinite(bf).all():
            bfmi = float(bf.min())
    if divergences is None or depth_hits is None or bfmi is None:
        issues.append("missing or nonfinite sampler diagnostics")
    if divergences:
        issues.append(f"{divergences} divergent transitions")
    if depth_hits is not None and depth_hits/n > threshold["treedepth_fraction"]:
        issues.append(f"{depth_hits} maximum treedepth hits")
    if bfmi is not None and bfmi < threshold["bfmi"]:
        issues.append("low E-BFMI")
    return {"status": "warning" if issues else "pass", "issues": issues, "rhat_max": rhat,
            "ess_bulk_min": ess_bulk, "ess_tail_min": ess_tail, "bad_rhat": bad_rhat, "bad_ess": bad_ess,
            "divergences": divergences, "treedepth_hits": depth_hits, "bfmi_min": bfmi,
            "nonfinite_parameters": nonfinite}


def analyze(draws, ref_draws, settings, threshold):
    cap = settings["max_parameters"]
    reference_names = sorted(ref_draws)
    available = sorted(n for n in draws if not n.endswith("__"))
    # Reference parameters always take priority over other transformed/generated quantities.
    selected = (list(n for n in reference_names if n in draws) + [n for n in available if n not in ref_draws])[:cap]
    sample_summary = summarize({n: draws[n] for n in selected})
    # If cap drops reference parameters, expose partial coverage instead of falsely passing.
    ref_selected = [n for n in reference_names if n in selected]
    ref_summary = summarize({n: ref_draws[n] for n in ref_selected}, reference=True) if ref_selected else {}
    missing = sorted(set(reference_names)-set(available))
    omitted = sorted(set(reference_names)-set(ref_selected)-set(missing))
    cmp = comparison(sample_summary, ref_summary, threshold) if ref_selected else {"status": "unavailable", "rows": {}, "compared": 0, "failed_parameters": [], "warning_parameters": []}
    cmp.update(missing=missing, omitted=omitted, reference_parameters=len(reference_names))
    if missing:
        cmp["status"] = "mismatch"
    elif omitted and cmp["status"] != "mismatch":
        cmp["status"] = "partial"
    # For posteriors with a reference, diagnose its named quantities; otherwise all selected outputs.
    diag_summary = {n: sample_summary[n] for n in ref_selected} if ref_selected else sample_summary
    diag = diagnose(draws, diag_summary, settings, threshold)
    status = ("accuracy_mismatch" if cmp["status"] == "mismatch" else "diagnostic_warning" if diag["status"] != "pass"
              else "no_reference" if not reference_names else "partial" if cmp["status"] in ("partial", "unavailable")
              else "accuracy_warning" if cmp["status"] == "warning" else "pass")
    if not reference_names and len(selected) < len(available) and status != "diagnostic_warning":
        status = "partial"
    return {"status": status, "accuracy": {k: v for k, v in cmp.items() if k != "rows"}, "diagnostics": diag,
            "available_parameters": len(available), "summarized_parameters": len(selected),
            "parameters": [{"parameter": n, **sample_summary[n], **{f"ref_{k}": v for k, v in ref_summary.get(n, {}).items()},
                            **{k: v for k, v in cmp["rows"].get(n, {}).items() if k != "parameter"}}
                           for n in selected]}
