"""Cross-lingual alignment (CLA) measures of Al Ali et al. (2026), "Is English Enough?"
(arXiv:2608.03446); reference code: github.com/KathyHaem/cla-metrics.

  ANC  mean absolute neuron-wise Pearson correlation over parallel sentences
       (Del & Fishel, 2022).
  abs  mutual nearest-neighbour retrieval accuracy under cosine similarity (xSIM).

Sentences are represented by the position-weighted mean of token states (p-wm;
Muennighoff, 2022). Pair alignment is the maximum over layers.
"""
from __future__ import annotations

from typing import List
import numpy as np


def pwm_pool(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Position-weighted mean. hidden: [b, s, d], mask: [b, s]; returns [b, d]."""
    hidden = np.asarray(hidden, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float64)
    b, s, _ = hidden.shape
    # w_t = t, where t counts real tokens only (1, 2, ...), so left and right padding
    # give identical weights
    w = mask * np.cumsum(mask, axis=1)
    denom = np.clip(w.sum(1, keepdims=True), 1e-9, None)
    return (hidden * w[:, :, None]).sum(1) / denom


def encode(model, tokenizer, sentences: List[str], batch_size: int = 16,
           max_length: int = 128, device: str | None = None) -> np.ndarray:
    """Per-layer p-wm sentence representations, shape [n_layers + 1, n, d]."""
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    chunks = None
    with torch.no_grad():
        for i in range(0, len(sentences), batch_size):
            enc = tokenizer(sentences[i:i + batch_size], return_tensors="pt",
                            padding=True, truncation=True, max_length=max_length).to(device)
            hs = model(**enc, output_hidden_states=True).hidden_states
            mask = enc["attention_mask"].cpu().numpy()
            pooled = [pwm_pool(h.float().cpu().numpy(), mask) for h in hs]
            if chunks is None:
                chunks = [[] for _ in pooled]
            for li, p in enumerate(pooled):
                chunks[li].append(p)
    tokenizer.padding_side = old_side
    return np.stack([np.concatenate(c, 0) for c in chunks], 0).astype(np.float32)


def _cos_matrix(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + eps)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + eps)
    return a @ b.T


def retrieval_abs(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of parallel pairs that are mutual nearest neighbours (two-directional P@1)."""
    C = _cos_matrix(np.asarray(a, float), np.asarray(b, float))
    diag = np.diag(C).copy()
    row = C.copy(); np.fill_diagonal(row, -np.inf)
    col = C.T.copy(); np.fill_diagonal(col, -np.inf)
    hit = (diag > row.max(1)) & (diag > col.max(1))
    return float(hit.mean())


def anc(a: np.ndarray, b: np.ndarray) -> float:
    """Average neuron-wise correlation: mean over neurons of |Pearson r| across sentences.

    Matches anc_scoring.py in the reference code (absolute, not signed, correlation).
    """
    a = np.asarray(a, float); b = np.asarray(b, float)
    ac = a - a.mean(0, keepdims=True); bc = b - b.mean(0, keepdims=True)
    sa = np.sqrt((ac ** 2).sum(0)); sb = np.sqrt((bc ** 2).sum(0))
    ok = (sa > 0) & (sb > 0)
    if not ok.any():
        return float("nan")
    r = (ac[:, ok] * bc[:, ok]).sum(0) / (sa[ok] * sb[ok])
    return float(np.abs(r).mean())


_MEASURES = {"anc": anc, "abs": retrieval_abs}


def cla_pair(reps_a: np.ndarray, reps_b: np.ndarray, measure: str = "anc",
             skip_embedding_layer: bool = False) -> float:
    """Alignment between two languages: the measure at the maximally aligned layer.

    reps_a, reps_b: [n_layers + 1, n, d], rows are parallel sentences. The embedding layer
    is included by default, as in get_alignment(layer="HIGHEST") of the reference code.
    """
    fn = _MEASURES[measure]
    start = 1 if (skip_embedding_layer and reps_a.shape[0] > 1) else 0
    vals = [fn(reps_a[L], reps_b[L]) for L in range(start, reps_a.shape[0])]
    return float(np.nanmax(vals))
