"""Few-shot translation and chrF++ scoring, after Al Ali et al. (2026).

Prompts contain parallel examples and no instruction; decoding is greedy. The reference
implementation caps generation at 1.5x the reference length; a fixed cap is used here.
"""
from __future__ import annotations

from typing import List, Tuple


def build_fewshot_prompt(shots: List[Tuple[str, str]], source: str) -> str:
    """One tab-separated (source, target) line per shot, then the query source line."""
    lines = []
    for s, t in shots:
        lines.append(f"{s}\t{t}")
    lines.append(f"{source}\t")
    return "\n".join(lines)


def translate_hf(model, tokenizer, sources: List[str], shots: List[Tuple[str, str]],
                 max_new_tokens: int = 128, batch_size: int = 8, device: str | None = None) -> List[str]:
    """Greedy few-shot translation; returns one hypothesis per source sentence."""
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"   # never cut the query sentence off the end

    out: List[str] = []
    prompts = [build_fewshot_prompt(shots, s) for s in sources]
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            enc = tokenizer(prompts[i:i + batch_size], return_tensors="pt", padding=True,
                            truncation=True, max_length=1024).to(device)
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            for text in tokenizer.batch_decode(new, skip_special_tokens=True):
                # hypothesis = first non-empty generated line
                out.append(next((ln.strip() for ln in text.splitlines() if ln.strip()), ""))
    return out


def chrf_pp(hypotheses: List[str], references: List[str]) -> float:
    """Corpus-level chrF++ (char_order=6, word_order=2, beta=2), on a 0-100 scale."""
    import sacrebleu
    metric = sacrebleu.CHRF(char_order=6, word_order=2, beta=2)
    return float(metric.corpus_score(hypotheses, [references]).score)
