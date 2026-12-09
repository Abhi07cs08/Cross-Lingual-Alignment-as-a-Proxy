"""Final statistics for the report, from the result files in ../results.

Run after rescore_reason.py and recompute_mt.py (see README):
  python report/final_stats.py && python report/figures.py
"""
import json, os, sys
import numpy as np
from scipy.stats import pearsonr
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from resources import resource_of
from stats_lib import corr_full, partial_full

R = os.path.join(HERE, "..", "results") + os.sep
mg = json.load(open(R + "reason_mgsm_qwen_qwen3-14b-base_v2_rescored.json"))
af = json.load(open(R + "reason_afrimgsm_qwen_qwen3-14b-base_v2_rescored.json"))
mt = json.load(open(R + "mt_qwen_qwen3-14b-base_recomputed_fixed.json"))

def block(name, d):
    langs = list(d)
    x = [d[l][0] for l in langs]; y = [d[l][1] for l in langs]; z = [resource_of(l) for l in langs]
    out = {"n": len(langs), "langs": langs,
           "pearson": corr_full(x, y, "pearson"), "spearman": corr_full(x, y, "spearman"),
           "partial": partial_full(x, y, z)}
    for k in ("pearson", "spearman", "partial"):
        v = out[k]; v.pop("boots", None)
        print(f"{name:28s} n={len(langs):2d} {k:8s} {v['r']:+.3f} [{v['lo']:+.2f},{v['hi']:+.2f}] sd={v['sd']:.2f} p={v['p']:.4f}")
    return out

S = {}
mgsm = {l: (r["cla"]["en"], r["accuracy"]) for l, r in mg["per_lang"].items() if l != "en"}
S["mgsm"] = block("MGSM", mgsm)
S["mgsm_no_sw"] = block("MGSM no sw", {l: v for l, v in mgsm.items() if l != "sw"})
S["mgsm_no_sw_te"] = block("MGSM no sw,te", {l: v for l, v in mgsm.items() if l not in ("sw", "te")})
afr = {l: (r["cla"]["en"], r["accuracy"]) for l, r in af["per_lang"].items() if l not in ("en", "fr")}
S["afri_african"] = block("AfriMGSM African", afr)
S["afri_with_fr"] = block("AfriMGSM +fr", {**afr, "fr": (af["per_lang"]["fr"]["cla"]["en"], af["per_lang"]["fr"]["accuracy"])})
S["afri_no_swa"] = block("AfriMGSM African no swa", {l: v for l, v in afr.items() if l != "swa"})
pooled = dict(mgsm); pooled.update({l: v for l, v in afr.items() if l != "swa"})
S["pooled"] = block("Pooled reasoning", pooled)
# pivots on MGSM
S["mgsm_pivots"] = {}
for p in mg["pivots"]:
    d = {l: (r["cla"][p], r["accuracy"]) for l, r in mg["per_lang"].items() if l != p}
    x = [v[0] for v in d.values()]; y = [v[1] for v in d.values()]
    c = corr_full(x, y, "pearson"); boots = c.pop("boots"); S["mgsm_pivots"][p] = c
    json.dump({"boots": list(map(float, boots))}, open(os.path.join(HERE, f"boots_mgsm_{p}.json"), "w"))
    print(f"MGSM pivot {p}: r={c['r']:+.3f} [{c['lo']:+.2f},{c['hi']:+.2f}] p={c['p']:.4f}")
# tiers
for thr in (0.6,):
    hi = [v[1] for v in pooled.values() if v[0] >= thr]; lo = [v[1] for v in pooled.values() if v[0] < thr]
    print(f"tier CLA>={thr}: n={len(hi)} mean acc {np.mean(hi):.3f} min {min(hi):.3f};  <{thr}: n={len(lo)} mean {np.mean(lo):.3f} max {max(lo):.3f}")
S["mt"] = {k: mt[k] for k in ("pivots_target_ne_pivot", "source_level_raw", "source_level_z", "chrf_mean_per_source")}
for k in ("source_level_raw", "source_level_z"):
    v = mt[k]
    for m in ("pearson", "spearman", "partial_spearman_resource"):
        print(f"MT {k} {m}: {v[m]['r']:+.3f} [{v[m]['ci_low']:+.2f},{v[m]['ci_high']:+.2f}]")
S["mgsm_per_lang"] = {l: r for l, r in mg["per_lang"].items()}
S["afri_per_lang"] = {l: r for l, r in af["per_lang"].items()}
for d in (S["mgsm_per_lang"], S["afri_per_lang"]):
    for r in d.values():
        r.pop("example_prompt", None)
# translation: English versus target-language alignment (Al Ali et al. comparison)
d = json.load(open(R + "mt_qwen_qwen3-14b-base.json"))
fix = json.load(open(R + "mt_fix_v2.json"))
cla = {tuple(k.split("|")): v for k, v in d["cla"].items()}
chrf = {tuple(k.split("|")): v for k, v in d["chrf"].items()}
for k, v in fix["chrf"].items():
    chrf[tuple(k.split("|"))] = v
srcs = [l for l in d["langs"] if l != "en"]


def mean_corr(pivot_of):
    rs = []
    for t in d["targets"]:
        xs, ys = [], []
        for s in srcs:
            if s == t or (s, t) not in chrf:
                continue
            xs.append(cla[(s, pivot_of(t))])
            ys.append(chrf[(s, t)])
        rs.append(pearsonr(xs, ys).statistic)
    return float(np.mean(rs))


S["mt_src_en"] = mean_corr(lambda t: "en")
S["mt_src_tgt"] = mean_corr(lambda t: t)
print("MT src-en %.3f  src-tgt %.3f" % (S["mt_src_en"], S["mt_src_tgt"]))
# similarity of alignment profiles across pivots (MGSM languages)
P = ["en", "es", "ru", "zh", "fr"]
prof = []
for i in range(len(P)):
    for j in range(i + 1, len(P)):
        ls = [l for l in mg["per_lang"] if l not in (P[i], P[j])]
        prof.append(pearsonr([mg["per_lang"][l]["cla"][P[i]] for l in ls],
                             [mg["per_lang"][l]["cla"][P[j]] for l in ls]).statistic)
S["pivot_profile_min"], S["pivot_profile_max"] = float(min(prof)), float(max(prof))
print("pivot profile correlations %.3f to %.3f" % (min(prof), max(prof)))
json.dump(S, open(os.path.join(HERE, "final_stats.json"), "w"), indent=1, default=float)
