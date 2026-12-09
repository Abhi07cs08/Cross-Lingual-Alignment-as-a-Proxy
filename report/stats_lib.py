"""Same statistics as the run harness (src/stats.py): percentile bootstrap over languages,
seed 0, 5000 resamples; partial Spearman via rank residualisation. Adds p-values and the
bootstrap standard deviation, which the report tables need."""
import numpy as np
from scipy.stats import pearsonr, spearmanr, rankdata, t as tdist


def _stat(x, y, method):
    if method == "pearson":
        return float(pearsonr(x, y).statistic)
    return float(spearmanr(x, y).statistic)


def _pval(x, y, method):
    if method == "pearson":
        return float(pearsonr(x, y).pvalue)
    return float(spearmanr(x, y).pvalue)


def corr_full(x, y, method="pearson", n_boot=5000, seed=0):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    r = _stat(x, y, method)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        xb = x[idx]
        yb = y[idx]
        if np.std(xb) == 0 or np.std(yb) == 0:
            continue
        boots.append(_stat(xb, yb, method))
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"r": r, "lo": float(lo), "hi": float(hi), "sd": float(boots.std(ddof=1)),
            "p": _pval(x, y, method), "n": n, "boots": boots}


def _resid(a, b):
    design = np.c_[np.ones_like(b, dtype=float), b.astype(float)]
    coef, *_ = np.linalg.lstsq(design, a.astype(float), rcond=None)
    return a - design @ coef


def partial_resid(x, y, z):
    """Rank residuals of x and y after removing rank(z); their correlation is the partial."""
    rx = rankdata(x)
    ry = rankdata(y)
    rz = rankdata(z)
    return _resid(rx, rz), _resid(ry, rz)


def partial_spearman(x, y, z):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    ex, ey = partial_resid(x, y, z)
    if np.std(ex) == 0 or np.std(ey) == 0:
        return float("nan")
    return float(pearsonr(ex, ey).statistic)


def partial_full(x, y, z, n_boot=5000, seed=0):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    n = len(x)
    r = partial_spearman(x, y, z)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rb = partial_spearman(x[idx], y[idx], z[idx])
        if rb == rb:
            boots.append(rb)
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    df = n - 3
    tval = r * np.sqrt(df / max(1e-12, 1 - r * r))
    p = float(2 * tdist.sf(abs(tval), df))
    return {"r": r, "lo": float(lo), "hi": float(hi), "sd": float(boots.std(ddof=1)),
            "p": p, "n": n, "boots": boots}


def stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""
