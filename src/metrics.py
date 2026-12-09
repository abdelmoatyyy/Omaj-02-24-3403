"""The three official metrics. src/evaluate.py checks them against the official scorer."""
import numpy as np
import pandas as pd

from .config import TRACKS

REVERSED = np.array([0, 2, 1, -1])   # EQ stays, FWD <-> BWD; NEG on a reversible pair never counts as consistent


def confusion(y, p):
    return np.bincount(np.asarray(y) * 4 + p, minlength=16).reshape(4, 4)


def weighted_f1(y, p):
    M = confusion(y, p)
    n = M.sum(1)
    return float((2 * np.diag(M) / np.maximum(M.sum(0) + n, 1) * n).sum() / n.sum())


def score(d, p):
    """[Weighted F1, SoftCons, HardCons] of predictions p for one track d."""
    d, y = d.reset_index(drop=True), d.y.values
    pos = pd.Series(range(len(d)), index=d.instance_id)
    r = d[(d.reverse_pair_id != "") & (d.instance_id < d.reverse_pair_id)]
    i, j = pos[r.instance_id].values, pos[r.reverse_pair_id].values
    return [weighted_f1(y, p), float((p[j] == REVERSED[p[i]]).mean()),
            float(((p[i] == y[i]) & (p[j] == y[j])).mean())]


def score_tracks(d, p):
    """{track: [three scores]}"""
    return {t: score(d[m], p[m]) for t in TRACKS for m in [(d.track == t).values]}


def mean_f1(d, p):
    """Weighted F1 averaged over the four tracks: the selection criterion everywhere."""
    return float(np.mean([weighted_f1(d.y.values[m], p[m]) for t in TRACKS for m in [(d.track == t).values]]))


def bootstrap_f1(d, p, n=1000, seed=0):
    """95% interval of Weighted F1, resampling phrase pairs (not single items)."""
    codes, uniq = pd.factorize(d.pair_id)
    M = np.zeros((len(uniq), 16))
    np.add.at(M, (codes, d.y.values * 4 + p), 1)
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        m = M[rng.integers(0, len(uniq), len(uniq))].sum(0).reshape(4, 4)
        s = m.sum(1)
        out.append((2 * np.diag(m) / np.maximum(m.sum(0) + s, 1) * s).sum() / s.sum())
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]
