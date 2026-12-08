#!/usr/bin/env python3
"""MT baseline: reproduction of the English-pivot result of Al Ali et al. (2026), with
additional pivot languages.

  1. p-wm sentence representations per layer on FLORES-200 devtest.
  2. CLA(src, p) by ANC at the maximally aligned layer, for each pivot p.
  3. Five-shot greedy translation src -> tgt, scored with chrF++.
  4. Per target, correlation of CLA with chrF++ across source languages; the mean over
     targets is reported for each pivot and for src-tgt.

Reference values (Al Ali et al., Table 6): src-en Pearson 0.63-0.88, above src-tgt.
Results are written after each language pair. Data and weights must be cached beforehand
(prefetch.py).
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np
from scipy.stats import pearsonr, spearmanr

from cla import encode, cla_pair
from translate import translate_hf, chrf_pp

# ISO code -> FLORES-200 code.
FLORES = {
    "en": "eng_Latn", "de": "deu_Latn", "es": "spa_Latn", "fr": "fra_Latn",
    "it": "ita_Latn", "pt": "por_Latn", "nl": "nld_Latn", "ru": "rus_Cyrl",
    "pl": "pol_Latn", "uk": "ukr_Cyrl", "cs": "ces_Latn", "ro": "ron_Latn",
    "el": "ell_Grek", "tr": "tur_Latn", "ar": "arb_Arab", "he": "heb_Hebr",
    "fa": "pes_Arab", "hi": "hin_Deva", "bn": "ben_Beng", "ta": "tam_Taml",
    "te": "tel_Telu", "th": "tha_Thai", "vi": "vie_Latn", "id": "ind_Latn",
    "ko": "kor_Hang", "ja": "jpn_Jpan", "zh": "cmn_Hans", "sw": "swh_Latn",
}

# Candidate pivots; those absent from --langs are dropped.
PIVOT_PREFERENCE = ["en", "es", "ru", "zh", "sw"]


def load_flores(codes, n):
    from datasets import load_dataset
    out = {}
    for iso, fl in codes.items():
        ds = load_dataset("openlanguagedata/flores_plus", fl, split="devtest")
        col = "text" if "text" in ds.column_names else ds.column_names[0]
        out[iso] = [r[col] for r in ds][:n]
    return out


def per_target_correlation(cla, chrf, languages, pivot="en", method="pearson"):
    """Mean over targets of corr(CLA, chrF) across source languages.

    pivot="tgt" uses CLA(src, tgt); any other value uses CLA(src, pivot).
    Returns (mean, {target: r}).
    """
    fn = pearsonr if method == "pearson" else spearmanr
    per_target = {}
    for tgt in languages:
        # when the target is the pivot itself, CLA(src, pivot) is src-tgt alignment,
        # which the English pivot never gets; skip it so all pivots are compared alike
        if pivot != "tgt" and tgt == pivot:
            continue
        srcs = []
        for l in languages:
            if l == tgt or (l, tgt) not in chrf:
                continue
            if pivot != "tgt" and (l == pivot or (l, pivot) not in cla):
                continue
            srcs.append(l)
        if len(srcs) < 3:
            continue
        x = [cla[(s, tgt)] if pivot == "tgt" else cla[(s, pivot)] for s in srcs]
        y = [chrf[(s, tgt)] for s in srcs]
        per_target[tgt] = float(fn(x, y).statistic)
    vals = [v for v in per_target.values() if v == v]
    return (float(np.mean(vals)) if vals else float("nan")), per_target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-14B-Base")
    ap.add_argument("--langs", default=",".join(FLORES))
    ap.add_argument("--targets", default="es,fr,de,ru,zh,sw,tr")
    ap.add_argument("--pivots", default="", help="comma list; default = preferred pivots present")
    ap.add_argument("--n-align", type=int, default=500)
    ap.add_argument("--n-translate", type=int, default=300)
    ap.add_argument("--measure", default="anc", choices=["anc", "abs"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default="results/mt_baseline.json")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    langs = [c for c in args.langs.split(",") if c]
    targets = [c for c in args.targets.split(",") if c and c in langs]
    assert "en" in langs, "English ('en') must be in --langs for the pivot direction"
    non_en = [c for c in langs if c != "en"]
    if args.pivots:
        pivots = [p for p in args.pivots.split(",") if p and p in langs]
    else:
        pivots = [p for p in PIVOT_PREFERENCE if p in langs]
    if "en" not in pivots:
        pivots = ["en"] + pivots
    codes = {c: FLORES[c] for c in langs}
    dtype = getattr(torch, args.dtype)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0 = time.time()
    def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
    log(f"model={args.model} langs={langs} targets={targets} pivots={pivots} "
        f"n_align={args.n_align} n_translate={args.n_translate}")

    sents = load_flores(codes, max(args.n_align, args.n_translate + 5))
    log(f"FLORES loaded ({time.time()-t0:.0f}s)")

    tok = AutoTokenizer.from_pretrained(args.model)
    # Hidden states are requested per call in encode(); enabling them globally exhausts
    # memory during generate().
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    log(f"model loaded ({time.time()-t0:.0f}s)")

    reps = {iso: encode(model, tok, sents[iso][:args.n_align], batch_size=args.batch_size)
            for iso in codes}
    log(f"encoded reps ({time.time()-t0:.0f}s)")

    # alignment is needed to every pivot and every target
    rhs = sorted(set(pivots) | set(targets))
    cla, chrf = {}, {}
    for s in non_en:
        for r in rhs:
            if s != r:
                cla[(s, r)] = cla_pair(reps[s], reps[r], args.measure)

    def summarise():
        out = {"model": args.model, "measure": args.measure, "langs": langs,
               "targets": targets, "pivots": pivots, "n_align": args.n_align,
               "n_translate": args.n_translate,
               "cla": {f"{a}|{b}": v for (a, b), v in cla.items()},
               "chrf": {f"{a}|{b}": v for (a, b), v in chrf.items()},
               "runtime_sec": round(time.time() - t0, 1)}
        for method in ("pearson", "spearman"):
            for p in pivots:
                m, per = per_target_correlation(cla, chrf, non_en, p, method)
                out[f"src_{p}_{method}"] = m
                out[f"per_target_{p}_{method}"] = per
            mt, pert = per_target_correlation(cla, chrf, non_en, "tgt", method)
            out[f"src_tgt_{method}"] = mt
            out[f"per_target_tgt_{method}"] = pert
        # percentile bootstrap CI of the mean per-target Pearson r, resampling targets
        for p in pivots:
            _, per = per_target_correlation(cla, chrf, non_en, p, "pearson")
            vals = [v for v in per.values() if v == v]
            if len(vals) >= 3:
                rng = np.random.default_rng(0)
                means = [float(np.mean(rng.choice(vals, len(vals), replace=True)))
                         for _ in range(5000)]
                lo, hi = np.percentile(means, [2.5, 97.5])
                out[f"src_{p}_pearson_ci"] = {"mean": float(np.mean(vals)),
                                              "ci_low": float(lo), "ci_high": float(hi),
                                              "n_targets": len(vals)}
        return out

    def dump():
        with open(args.out, "w") as f:
            json.dump(summarise(), f, indent=2)

    dump()
    for t in targets:
        for s in non_en:
            if s == t:
                continue
            shots = list(zip(sents[s][:5], sents[t][:5]))
            src_eval = sents[s][5:5 + args.n_translate]
            tgt_ref = sents[t][5:5 + args.n_translate]
            hyps = translate_hf(model, tok, src_eval, shots,
                                max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
            chrf[(s, t)] = chrf_pp(hyps, tgt_ref)
            dump()
            log(f"{s}->{t}  CLA_en={cla.get((s,'en'), float('nan')):.3f}  chrF={chrf[(s,t)]:.1f}")

    out = summarise()
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 70)
    print(f"RESULT  src-en(Pearson)={out['src_en_pearson']:+.3f}  src-tgt={out['src_tgt_pearson']:+.3f}")
    print(f"        src-en(Spearman)={out['src_en_spearman']:+.3f}  src-tgt={out['src_tgt_spearman']:+.3f}")
    print("  pivots (Pearson, mean per-target):")
    for p in pivots:
        print(f"    {p}: {out.get(f'src_{p}_pearson', float('nan')):+.3f}")
    print(f"  English pivot {'HOLDS' if out['src_en_pearson'] > out['src_tgt_pearson'] else 'does NOT hold'}"
          f"  (paper src-en ~0.63-0.88)")
    print(f"written to {args.out}  ({out['runtime_sec']:.0f}s)")
    print("=" * 70)


if __name__ == "__main__":
    sys.exit(main())
