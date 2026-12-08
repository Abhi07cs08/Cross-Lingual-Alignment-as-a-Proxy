#!/usr/bin/env python3
"""Recompute the MT analyses from a finished run_repro.py result file (CPU only, seconds).

  python src/recompute_mt.py results/mt_qwen_qwen3-14b-base.json [results/mt_fix_v2.json]

An optional second file (a later run_repro.py run over a subset of languages) replaces
the chrF++ of every pair it contains, e.g. pairs rerun after a fix.

1. Pivot comparison: mean over targets of the per-target Pearson correlation between
   CLA(src, pivot) and chrF++, skipping the target that equals the pivot, with a
   bootstrap CI that resamples SOURCE languages (not targets).
2. Source-level analysis: CLA(src, en) against chrF++ averaged over targets, with
   chrF++ first standardised within each target (z-score across sources), so that a
   source that is itself a target is not helped or hurt by which target it skips;
   Pearson, Spearman and the partial Spearman controlling for resource class, each with
   a bootstrap CI over source languages; repeated after dropping sources whose mean
   chrF++ is below 10 and below 20.

Writes <input>_recomputed.json next to the input.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
from scipy.stats import pearsonr

from stats import corr_with_ci, partial_spearman_with_ci
from resources import resource_of


def load(path):
    with open(path) as f:
        d = json.load(f)
    cla = {}
    for k, v in d["cla"].items():
        a, b = k.split("|")
        cla[(a, b)] = v
    chrf = {}
    for k, v in d["chrf"].items():
        a, b = k.split("|")
        chrf[(a, b)] = v
    return d, cla, chrf


def pivot_mean(cla, chrf, sources, targets, pivot):
    """Mean over targets (target != pivot) of Pearson r across the given sources."""
    rs = []
    for t in targets:
        if t == pivot:
            continue
        xs, ys = [], []
        for s in sources:
            if s == t or s == pivot:
                continue
            if (s, t) not in chrf or (s, pivot) not in cla:
                continue
            xs.append(cla[(s, pivot)])
            ys.append(chrf[(s, t)])
        if len(xs) >= 3 and np.std(xs) > 0 and np.std(ys) > 0:
            rs.append(float(pearsonr(xs, ys).statistic))
    if not rs:
        return float("nan")
    return float(np.mean(rs))


def pivot_table(cla, chrf, sources, targets, pivots, n_boot=2000, seed=0):
    out = {}
    rng = np.random.default_rng(seed)
    for p in pivots:
        point = pivot_mean(cla, chrf, sources, targets, p)
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(sources), len(sources))
            # resampled sources may repeat; give duplicates distinct names
            resampled_cla = {}
            resampled_chrf = {}
            names = []
            for j, i in enumerate(idx):
                s = sources[i]
                name = s + "#" + str(j)
                names.append(name)
                for t in targets + [p]:
                    if (s, t) in chrf:
                        resampled_chrf[(name, t)] = chrf[(s, t)]
                    if (s, t) in cla:
                        resampled_cla[(name, t)] = cla[(s, t)]
            # sources equal to a target or the pivot are excluded by their base name
            b = _pivot_mean_named(resampled_cla, resampled_chrf, names, targets, p)
            if b == b:
                boots.append(b)
        lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (float("nan"), float("nan")))
        out[p] = {"mean_pearson": point, "ci_low": float(lo), "ci_high": float(hi)}
    return out


def _pivot_mean_named(cla, chrf, names, targets, pivot):
    rs = []
    for t in targets:
        if t == pivot:
            continue
        xs, ys = [], []
        for n in names:
            base = n.split("#")[0]
            if base == t or base == pivot:
                continue
            if (n, t) not in chrf or (n, pivot) not in cla:
                continue
            xs.append(cla[(n, pivot)])
            ys.append(chrf[(n, t)])
        if len(xs) >= 3 and np.std(xs) > 0 and np.std(ys) > 0:
            rs.append(float(pearsonr(xs, ys).statistic))
    if not rs:
        return float("nan")
    return float(np.mean(rs))


def standardise_per_target(chrf, targets):
    """chrF++ as a z-score within each target, across all sources of that target."""
    z = {}
    for t in targets:
        vals = []
        for (s, tt), v in chrf.items():
            if tt == t:
                vals.append(v)
        if len(vals) < 2:
            continue
        mean = float(np.mean(vals))
        sd = float(np.std(vals))
        if sd == 0:
            continue
        for (s, tt), v in chrf.items():
            if tt == t:
                z[(s, tt)] = (v - mean) / sd
    return z


def source_level(cla, chrf, sources, targets, min_chrf=None, score=None):
    """CLA(src, en) against the mean over targets of `score` (default: raw chrF++).
    `min_chrf` filters on the raw mean chrF++ of the source."""
    if score is None:
        score = chrf
    rows = []
    for s in sources:
        if (s, "en") not in cla:
            continue
        raw = []
        vals = []
        for t in targets:
            if t != s and (s, t) in score:
                vals.append(score[(s, t)])
                raw.append(chrf[(s, t)])
        if not vals or resource_of(s) is None:
            continue
        if min_chrf is not None and float(np.mean(raw)) < min_chrf:
            continue
        rows.append((s, cla[(s, "en")], float(np.mean(vals)), resource_of(s)))
    x = [r[1] for r in rows]
    y = [r[2] for r in rows]
    z = [r[3] for r in rows]
    return {"langs": [r[0] for r in rows], "n": len(rows),
            "per_source": {r[0]: {"cla_en": r[1], "score": r[2], "resource": r[3]} for r in rows},
            "pearson": corr_with_ci(x, y, "pearson"),
            "spearman": corr_with_ci(x, y, "spearman"),
            "partial_spearman_resource": partial_spearman_with_ci(x, y, z)}


def main():
    path = sys.argv[1]
    d, cla, chrf = load(path)
    out = {"source": os.path.basename(path)}
    if len(sys.argv) > 2:
        _, _, fix = load(sys.argv[2])
        for k, v in fix.items():
            chrf[k] = v
        out["replaced_pairs_from"] = os.path.basename(sys.argv[2])
        out["n_replaced_pairs"] = len(fix)
    targets = d["targets"]
    pivots = d["pivots"]
    sources = []
    for l in d["langs"]:
        if l != "en":
            sources.append(l)
    z = standardise_per_target(chrf, targets)
    out["pivots_target_ne_pivot"] = pivot_table(cla, chrf, sources, targets, pivots)
    out["source_level_raw"] = source_level(cla, chrf, sources, targets)
    out["source_level_z"] = source_level(cla, chrf, sources, targets, score=z)
    out["source_level_z_chrf_ge_10"] = source_level(cla, chrf, sources, targets, 10, score=z)
    out["source_level_z_chrf_ge_20"] = source_level(cla, chrf, sources, targets, 20, score=z)
    out["chrf_mean_per_source"] = {}
    for s in sources:
        vals = []
        for t in targets:
            if t != s and (s, t) in chrf:
                vals.append(chrf[(s, t)])
        if vals:
            out["chrf_mean_per_source"][s] = float(np.mean(vals))
    suffix = "_recomputed_fixed.json" if len(sys.argv) > 2 else "_recomputed.json"
    dst = os.path.splitext(path)[0] + suffix
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)

    print("pivot comparison (target == pivot skipped; 95% CI over source languages)")
    for p, v in out["pivots_target_ne_pivot"].items():
        print(f"  {p}: {v['mean_pearson']:+.3f} [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}]")
    for key in ("source_level_raw", "source_level_z", "source_level_z_chrf_ge_10",
                "source_level_z_chrf_ge_20"):
        v = out[key]
        ps = v["partial_spearman_resource"]
        print(f"{key}: n={v['n']}  Pearson {v['pearson']['r']:+.3f}  Spearman {v['spearman']['r']:+.3f}"
              f"  partial {ps['r']:+.3f} [{ps['ci_low']:+.3f}, {ps['ci_high']:+.3f}]")
    print("written to", dst)


if __name__ == "__main__":
    main()
