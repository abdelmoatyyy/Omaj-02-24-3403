"""Simple baselines: random and majority (the organisers' baselines) and TF-IDF + logistic regression."""
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .config import BASELINE_SEED, TRACKS


def _tfidf(tr, dv):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2)
    vec.fit(pd.concat([tr.text1, tr.text2]))

    def features(d):
        a, b = vec.transform(d.text1), vec.transform(d.text2)
        return hstack([a, b, abs(a - b)]).tocsr()
    return LogisticRegression(max_iter=500, C=5).fit(features(tr), tr.y).predict(features(dv))


def predict_all(train, dev):
    """{baseline name: dev predictions}, each trained separately per track."""
    out = {n: np.zeros(len(dev), int) for n in ("Random", "Majority", "TF-IDF")}
    rng = np.random.default_rng(BASELINE_SEED)
    for t in TRACKS:
        m, tr = (dev.track == t).values, train[train.track == t]
        out["Random"][m] = rng.integers(0, 4, m.sum())
        out["Majority"][m] = tr.y.mode()[0]
        out["TF-IDF"][m] = _tfidf(tr, dev[m])
    return out
