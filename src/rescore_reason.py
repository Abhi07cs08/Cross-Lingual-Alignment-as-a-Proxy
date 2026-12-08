#!/usr/bin/env python3
"""Re-score a finished reasoning run from its saved generations (CPU only, no model).

  python src/rescore_reason.py results/reason_mgsm_qwen_qwen3-14b-base_v2.json

Reads <run>.json and <run>_generations.jsonl, re-extracts every answer with the current
extract_answer(), recomputes per-language accuracy and the correlation statistics, and
writes <run>_rescored.json. Use this after any change to answer extraction, so that the
reported numbers always come from the code in the repository.
"""
from __future__ import annotations
import json, os, sys

from run_reason import extract_answer, compute_stats


def main():
    path = sys.argv[1]
    with open(path) as f:
        res = json.load(f)
    gens_path = os.path.splitext(path)[0] + "_generations.jsonl"

    correct = {}
    total = {}
    no_answer = {}
    changed = {}
    with open(gens_path, encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            lang = g["lang"]
            fmt = res["per_lang"].get(lang, {}).get("format", {})
            pred = extract_answer(g["answer"], lang, fmt.get("answer_phrase", ""))
            if lang not in total:
                total[lang] = 0
                correct[lang] = 0
                no_answer[lang] = 0
                changed[lang] = 0
            total[lang] += 1
            if pred is None:
                no_answer[lang] += 1
            if pred is not None and pred == g["gold"]:
                correct[lang] += 1
            if pred != g["pred"]:
                changed[lang] += 1

    for lang in total:
        rec = res["per_lang"][lang]
        old = rec.get("accuracy")
        rec["accuracy"] = correct[lang] / total[lang]
        rec["n"] = total[lang]
        rec["n_no_answer"] = no_answer[lang]
        print(f"{lang:4s} acc {old:.3f} -> {rec['accuracy']:.3f}   "
              f"predictions changed: {changed[lang]}")

    res.update(compute_stats(res["per_lang"], res["pivots"]))
    dst = os.path.splitext(path)[0] + "_rescored.json"
    with open(dst, "w") as f:
        json.dump(res, f, indent=2)
    print("written to", dst)


if __name__ == "__main__":
    main()
