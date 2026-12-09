#!/usr/bin/env python3
"""Reasoning arm: cross-lingual alignment as a predictor of multilingual reasoning accuracy.

For each language, CLA to each pivot (p-wm, ANC, maximally aligned layer; FLORES-200) and
accuracy on MGSM or AfriMGSM (8-shot native chain-of-thought, greedy decoding) are
measured. Across languages, CLA is correlated with accuracy per pivot, with bootstrap CIs
and a partial Spearman correlation controlling for resource level.

Results are written after each language; languages whose data fail to load are recorded
and skipped. Data and weights must be cached beforehand (prefetch.py).
"""
from __future__ import annotations
import argparse, json, os, re, time, unicodedata
import numpy as np
from cla import encode, cla_pair
from stats import corr_with_ci, partial_spearman_with_ci
from resources import resource_of

# ISO code -> (dataset config, FLORES+ config)
MGSM = {
    "en": ("en", "eng_Latn"), "de": ("de", "deu_Latn"), "es": ("es", "spa_Latn"),
    "fr": ("fr", "fra_Latn"), "ru": ("ru", "rus_Cyrl"), "zh": ("zh", "cmn_Hans"),
    "ja": ("ja", "jpn_Jpan"), "th": ("th", "tha_Thai"), "sw": ("sw", "swh_Latn"),
    "bn": ("bn", "ben_Beng"), "te": ("te", "tel_Telu"),
}
AFRIMGSM = {
    "en": ("eng", "eng_Latn"), "fr": ("fra", "fra_Latn"), "amh": ("amh", "amh_Ethi"),
    "swa": ("swa", "swh_Latn"), "hau": ("hau", "hau_Latn"), "ibo": ("ibo", "ibo_Latn"),
    "kin": ("kin", "kin_Latn"), "lin": ("lin", "lin_Latn"), "lug": ("lug", "lug_Latn"),
    "orm": ("orm", "gaz_Latn"), "sna": ("sna", "sna_Latn"), "sot": ("sot", "sot_Latn"),
    "twi": ("twi", "twi_Latn_akua1239"), "ewe": ("ewe", "ewe_Latn"), "wol": ("wol", "wol_Latn"),
    "xho": ("xho", "xho_Latn"), "yor": ("yor", "yor_Latn"), "zul": ("zul", "zul_Latn"),
}
DATASETS = {"mgsm": ("juletxara/mgsm", MGSM), "afrimgsm": ("masakhane/afrimgsm", AFRIMGSM)}

# Candidate pivots; those absent from --langs are dropped. English is always included.
PIVOT_PREFERENCE = ["en", "es", "ru", "zh", "fr"]


_CJK_NUM = {"〇": 0, "零": 0, "一": 1, "二": 2, "兩": 2, "两": 2, "三": 3, "四": 4,
            "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "百": 100,
            "千": 1000, "萬": 10000, "万": 10000, "億": 10 ** 8, "亿": 10 ** 8}
_CJK_RE = re.compile("[" + "".join(_CJK_NUM) + "]+")


def _cjk_run_to_int(run: str):
    """Integer value of a run of CJK numerals, e.g. 二十三 -> 23."""
    total = 0      # sum of completed 10^4 groups
    section = 0    # value within the current 10^4 group
    number = 0     # pending digit
    for ch in run:
        v = _CJK_NUM[ch]
        if v >= 10000:
            section = (section + number) * v
            total += section
            section = 0
            number = 0
        elif v >= 10:
            if number == 0:
                number = 1            # 十 alone denotes 10
            section += number * v
            number = 0
        else:
            number = v
    val = total + section + number
    return val


# Languages that write decimals with a comma and group thousands with a dot or space.
COMMA_DECIMAL = {"de", "es", "fr", "ru", "fra", "sw", "swa"}
# Languages that also group thousands with a plain space ("1 000").
SPACE_THOUSANDS = {"fr", "fra", "ru"}


def _normalise_numbers(text: str, lang: str = "") -> str:
    """Map numerals to ASCII digits and remove thousands separators.

    Unicode decimal digits (Bengali, Thai, Devanagari, full-width) become ASCII. CJK
    numerals are converted only when the text has no ASCII digit at all, so that words
    such as 一些 are left alone. A comma or a thin/no-break space followed by exactly
    three digits is a thousands separator; in comma-decimal languages so is a dot.
    Remaining decimal commas become dots. Line breaks and ordinary spaces never join
    two numbers.
    """
    out = []
    for ch in text:
        if ch.isdigit() and not ("0" <= ch <= "9"):
            d = unicodedata.digit(ch, None)
            out.append(str(d) if d is not None else ch)
        else:
            out.append(ch)
    s = "".join(out)
    if not re.search(r"[0-9]", s):
        s = _CJK_RE.sub(lambda m: str(_cjk_run_to_int(m.group(0))), s)
    s = re.sub(r"(?<=\d)[,   ](?=\d{3}(?!\d))", "", s)
    if lang in SPACE_THOUSANDS:
        s = re.sub(r"(?<!\d)(\d{1,3})((?: \d{3})+)(?!\d)",
                   lambda m: m.group(1) + m.group(2).replace(" ", ""), s)
    if lang in COMMA_DECIMAL:
        s = re.sub(r"(?<=\d)\.(?=\d{3}(?!\d))", "", s)
        s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    return s


# A minus sign counts only when it does not follow a letter: Bantu languages attach
# prefixes with a hyphen ("ngu-3", "ali-16"), which is not a negative number.
_NUM = r"(?:(?<![^\W\d_])-)?\d+(?:\.\d+)?"


def _to_int(s):
    """Integer value of a numeric string, or None if it is not a whole number."""
    try:
        v = float(s)
    except Exception:
        return None
    if v != v or v in (float("inf"), float("-inf")) or abs(v) > 1e15:
        return None   # absurdly long digit strings are not answers
    if abs(v - round(v)) > 1e-6:
        return None
    return int(round(v))


def extract_answer(text: str, lang: str = "", answer_phrase: str = ""):
    """Final integer answer of a chain-of-thought generation, or None.

    `text` must already be cut at the end of the model's own answer (see cut_generation).
    The last number after the language's own answer phrase ("Die Antwort lautet", "答案是",
    taken from the exemplars) is used; otherwise the last number in the text.
    """
    t = _normalise_numbers(text, lang)
    if answer_phrase:
        m = re.findall(re.escape(answer_phrase.strip()) + r"\s*\$?\s*(" + _NUM + ")", t)
        if m:
            return _to_int(m[-1])
    nums = re.findall(_NUM, t)
    return _to_int(nums[-1]) if nums else None


def flores_sents(fl, n):
    from datasets import load_dataset
    ds = load_dataset("openlanguagedata/flores_plus", fl, split="devtest")
    col = "text" if "text" in ds.column_names else ds.column_names[0]
    return [r[col] for r in ds][:n]


def load_split(ds_id, cfg, split):
    from datasets import load_dataset
    return list(load_dataset(ds_id, cfg, split=split))


def _leading_label(texts):
    """Label shared by all texts, e.g. 'Frage:' or '问题：', with the whitespace after it.

    Returns ('', '') when the texts do not all start with the same short 'word:' label.
    """
    labels = []
    for t in texts:
        m = re.match(r"\s*([^\n:：]{1,40}?[:：])(\s*)", t or "")
        if not m:
            return "", ""
        labels.append((m.group(1), m.group(2)))
    first = labels[0]
    for lab in labels:
        if lab[0] != first[0]:
            return "", ""
    return first[0], (first[1] or " ")


def _answer_phrase(answers):
    """Phrase that introduces the final number in every exemplar answer, e.g.
    'Die Antwort lautet' or '答案是'; '' if the exemplars share none."""
    befores = []
    for a in answers:
        a = (a or "").strip()
        nums = list(re.finditer(r"\d[\d,.]*", a))
        if not nums:
            return ""
        befores.append(a[:nums[-1].start()])
    common = befores[0]
    for b in befores[1:]:
        k = 0
        while k < len(common) and k < len(b) and common[-1 - k] == b[-1 - k]:
            k += 1
        common = common[len(common) - k:] if k else ""
        if not common:
            return ""
    # keep only the last clause, e.g. '个。答案是' -> '答案是'
    common = re.split(r"[.!?。！？]\s*", common)[-1]
    common = common.strip().lstrip(",:;，")
    if len(common.replace(" ", "")) < 2:
        return ""
    return common.strip()


def prompt_format(shots):
    """Question label, answer cue and answer phrase used by this language's exemplars.

    MGSM and AfriMGSM exemplars carry native labels ('Frage: ...' and
    'Schritt-für-Schritt-Antwort: ...'). The test question is given the same label and
    the same answer cue, as in lm-eval's mgsm_native_cot. Exemplars without a
    chain-of-thought answer are given their gold number as the answer.
    """
    q_label, q_sep = _leading_label([ex["question"] for ex in shots])
    has_cot = []
    for ex in shots:
        has_cot.append(bool((ex.get("answer") or "").strip()))
    answers = []
    for ex in shots:
        if (ex.get("answer") or "").strip():
            answers.append(ex["answer"])
    a_label, a_sep = _leading_label(answers) if answers else ("", "")
    phrase = _answer_phrase(answers) if answers else ""
    return {"q_label": q_label, "q_sep": q_sep, "a_label": a_label, "a_sep": a_sep,
            "answer_phrase": phrase, "n_shots_with_cot": sum(has_cot), "n_shots": len(shots)}


def _shot_answer(ex, fmt):
    ans = (ex.get("answer") or "").strip()
    if ans:
        return ans
    # no worked answer in the dataset: show the gold number after the answer cue
    num = str(ex.get("answer_number", "")).strip()
    if fmt["a_label"]:
        return fmt["a_label"] + fmt["a_sep"] + num
    return num


def build_prompt(shots, question, fmt):
    """Exemplars separated by blank lines, then the labelled test question and answer cue."""
    p = ""
    for ex in shots:
        p += ex["question"].strip() + "\n" + _shot_answer(ex, fmt) + "\n\n"
    q = question.strip()
    if fmt["q_label"] and not q.startswith(fmt["q_label"]):
        q = fmt["q_label"] + fmt["q_sep"] + q
    p += q + "\n"
    if fmt["a_label"]:
        p += fmt["a_label"]
    return p


def cut_generation(text, fmt):
    """The model's own answer: text up to the first blank line or the next question label."""
    cut = re.split(r"\n\s*\n", text, maxsplit=1)[0]
    if fmt["q_label"]:
        cut = cut.split("\n" + fmt["q_label"])[0]
    cut = re.split(r"\n\s*(?:Question|Q)\s*[:.]", cut)[0]
    return cut


def _generate_batch(model, tok, batch, stops, max_new_tokens, max_length):
    """Generate one batch; on CUDA out-of-memory, split it in half and retry."""
    import torch
    try:
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_length).to(model.device)
        kw = dict(max_new_tokens=max_new_tokens, do_sample=False,
                  pad_token_id=tok.pad_token_id)
        try:
            gen = model.generate(**enc, stop_strings=stops, tokenizer=tok, **kw)
        except (TypeError, ValueError):
            gen = model.generate(**enc, **kw)
        new = gen[:, enc["input_ids"].shape[1]:]
        return tok.batch_decode(new, skip_special_tokens=True)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(batch) == 1:
            raise
        half = len(batch) // 2
        first = _generate_batch(model, tok, batch[:half], stops, max_new_tokens, max_length)
        second = _generate_batch(model, tok, batch[half:], stops, max_new_tokens, max_length)
        return first + second


def generate_cot(model, tok, prompts, fmt, max_new_tokens=512, batch_size=8,
                 max_length=4096):
    """Greedy generation. Prompts are truncated from the LEFT, so the test question is
    never lost; returns (raw generations, number of prompts over max_length)."""
    import torch
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    old_side, old_trunc = tok.padding_side, tok.truncation_side
    tok.padding_side = "left"
    tok.truncation_side = "left"
    n_over = 0
    for p in prompts:
        if len(tok(p)["input_ids"]) > max_length:
            n_over += 1
    stops = ["\n\n"]
    if fmt["q_label"]:
        stops.append("\n" + fmt["q_label"])
    out = []
    try:
        with torch.no_grad():
            for i in range(0, len(prompts), batch_size):
                out.extend(_generate_batch(model, tok, prompts[i:i + batch_size], stops,
                                           max_new_tokens, max_length))
    finally:
        # encode() pools with positions from the attention mask, but restore anyway
        tok.padding_side, tok.truncation_side = old_side, old_trunc
    return out, n_over


def compute_stats(per_lang, pivots):
    """Per pivot, correlation of CLA(lang, pivot) with accuracy across languages; for the
    English pivot, also the partial Spearman correlation given resource class.
    """
    out = {"pivots": {}}
    for p in pivots:
        rows = {l: v for l, v in per_lang.items()
                if l != p and "accuracy" in v and v.get("cla", {}).get(p) is not None}
        if len(rows) < 3:
            continue
        x = [v["cla"][p] for v in rows.values()]
        y = [v["accuracy"] for v in rows.values()]
        out["pivots"][p] = {
            "pearson": corr_with_ci(x, y, "pearson"),
            "spearman": corr_with_ci(x, y, "spearman"),
            "langs": list(rows),
        }
    # top-level English-pivot keys, read by analyze.py
    if "en" in out["pivots"]:
        out["src_en_vs_accuracy_pearson"] = out["pivots"]["en"]["pearson"]["r"]
        out["src_en_vs_accuracy_spearman"] = out["pivots"]["en"]["spearman"]["r"]
        out["n_langs_scored"] = out["pivots"]["en"]["pearson"]["n"]
    rows = {l: v for l, v in per_lang.items()
            if l != "en" and "accuracy" in v and v.get("cla", {}).get("en") is not None
            and resource_of(l) is not None}
    if len(rows) >= 5:
        x = [v["cla"]["en"] for v in rows.values()]
        y = [v["accuracy"] for v in rows.values()]
        z = [resource_of(l) for l in rows]
        out["partial_spearman_en_controlling_resource"] = partial_spearman_with_ci(x, y, z)
        out["partial_resource_langs"] = list(rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mgsm", "afrimgsm"], default="mgsm")
    ap.add_argument("--model", default="Qwen/Qwen3-14B-Base")
    ap.add_argument("--langs", default="")
    ap.add_argument("--pivots", default="", help="comma list; default = preferred pivots present")
    ap.add_argument("--n-align", type=int, default=800)
    ap.add_argument("--n-reason", type=int, default=250, help="problems per language (use 5 for a smoke test)")
    ap.add_argument("--shots", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--only", default="",
                    help="comma list: evaluate only these languages (the others in --langs "
                         "are still used as pivots), e.g. to redo one failed language")
    ap.add_argument("--out", default="results/reason.json")
    args = ap.parse_args()

    ds_id, LMAP = DATASETS[args.dataset]
    langs = [l for l in args.langs.split(",") if l] or list(LMAP)
    assert "en" in langs, "keep 'en' in --langs (English is the anchor pivot)"
    if args.pivots:
        pivots = [p for p in args.pivots.split(",") if p and p in langs]
    else:
        pivots = [p for p in PIVOT_PREFERENCE if p in langs]
    if "en" not in pivots:
        pivots = ["en"] + pivots

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0 = time.time()
    def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

    log(f"dataset={args.dataset} model={args.model} langs={langs} pivots={pivots} "
        f"n_align={args.n_align} n_reason={args.n_reason}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype))
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    log(f"model loaded ({time.time()-t0:.0f}s)")

    # pivot representations are computed once and reused
    pivot_reps = {}
    for p in pivots:
        pivot_reps[p] = encode(model, tok, flores_sents(LMAP[p][1], args.n_align), batch_size=16)
        log(f"cached pivot reps: {p}")

    results = {"dataset": args.dataset, "model": args.model, "measure": "anc",
               "n_align": args.n_align, "n_reason": args.n_reason, "pivots": pivots,
               "per_lang": {}}

    gens_path = os.path.splitext(args.out)[0] + "_generations.jsonl"
    gens_f = open(gens_path, "w", encoding="utf-8")

    def dump():
        results.update({k: v for k, v in compute_stats(results["per_lang"], pivots).items()})
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

    only = [l for l in args.only.split(",") if l]
    for lang in langs:
        if only and lang not in only:
            continue
        cfg, fl = LMAP[lang]
        rec = {"cla": {}}
        try:
            reps = pivot_reps.get(lang)
            if reps is None:
                reps = encode(model, tok, flores_sents(fl, args.n_align), batch_size=16)
            for p in pivots:
                rec["cla"][p] = 1.0 if p == lang else cla_pair(reps, pivot_reps[p], "anc")
            rec["cla_en"] = rec["cla"].get("en")
        except Exception as e:
            rec["align_error"] = str(e)[:200]
        try:
            shots = load_split(ds_id, cfg, "train")[:args.shots]
            test = load_split(ds_id, cfg, "test")[:args.n_reason]
            fmt = prompt_format(shots)
            rec["format"] = fmt
            prompts = [build_prompt(shots, ex["question"], fmt) for ex in test]
            raw, n_over = generate_cot(model, tok, prompts, fmt, args.max_new_tokens,
                                       args.batch_size)
            rec["n_prompts_over_limit"] = n_over
            correct = 0
            n_none = 0
            for i in range(len(test)):
                cut = cut_generation(raw[i], fmt)
                pred = extract_answer(cut, lang, fmt["answer_phrase"])
                gold = _to_int(str(test[i]["answer_number"]))
                if pred is None:
                    n_none += 1
                if pred is not None and pred == gold:
                    correct += 1
                gens_f.write(json.dumps({"lang": lang, "i": i, "gold": gold, "pred": pred,
                                         "answer": cut, "raw": raw[i]},
                                        ensure_ascii=False) + "\n")
            gens_f.flush()
            rec["accuracy"] = correct / len(test)
            rec["n"] = len(test)
            rec["n_no_answer"] = n_none
            rec["example_prompt"] = prompts[0]
            if args.n_reason <= 10:
                # smoke test: show what the model actually wrote
                log(f"{lang} prompt tail: {prompts[0][-160:]!r}")
                log(f"{lang} raw[0]: {raw[0][:300]!r}")
                log(f"{lang} cut[0]: {cut_generation(raw[0], fmt)!r}  gold={test[0]['answer_number']}")
        except Exception as e:
            rec["reason_error"] = str(e)[:200]
        results["per_lang"][lang] = rec
        dump()
        log(f"{lang:4s}  CLA_en={rec.get('cla_en', float('nan')) or float('nan'):.3f}  "
            f"acc={rec.get('accuracy', float('nan')):.3f}  n={rec.get('n','-')}  "
            f"no_answer={rec.get('n_no_answer','-')}  over_limit={rec.get('n_prompts_over_limit','-')}  "
            f"phrase={rec.get('format', {}).get('answer_phrase', '')!r}"
            + ("  [ALIGN FAIL]" if "align_error" in rec else "")
            + (f"  [REASON FAIL: {rec['reason_error']}]" if "reason_error" in rec else ""))

    dump()
    gens_f.close()
    print("\n" + "=" * 70)
    pe = results.get("src_en_vs_accuracy_pearson", float("nan"))
    sp = results.get("src_en_vs_accuracy_spearman", float("nan"))
    print(f"RESULT [{args.dataset}]  English-pivot alignment vs reasoning accuracy:  "
          f"Pearson={pe:+.3f}  Spearman={sp:+.3f}  (n={results.get('n_langs_scored','?')} langs)")
    part = results.get("partial_spearman_en_controlling_resource")
    if part:
        print(f"  partial Spearman (controlling resource level): {part['r']:+.3f} "
              f"[{part['ci_low']:+.3f}, {part['ci_high']:+.3f}]")
    for p, s in results.get("pivots", {}).items():
        pr = s["pearson"]
        print(f"  pivot {p}: Pearson {pr['r']:+.3f} [{pr['ci_low']:+.3f}, {pr['ci_high']:+.3f}]  (n={pr['n']})")
    print(f"written to {args.out} and {gens_path}   ({time.time()-t0:.0f}s)")
    print("=" * 70)


if __name__ == "__main__":
    main()
