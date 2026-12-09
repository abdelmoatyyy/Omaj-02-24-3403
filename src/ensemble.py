"""Load saved model predictions and combine them.

Every run file stores, for one model and fold, log-probabilities of each item read in the given
order ("fw") and with the two phrases swapped ("bw", already mapped back to the given order).
"""
import itertools
import json

import numpy as np

from .config import ALL_MODELS, DEFAULTS, MODELS, N_FOLDS, RUNS, TRAIN_SEED
from .data import item_ids
from .metrics import mean_f1

OFFSETS = sorted(np.arange(-4, 4.01, 0.25), key=abs)         # ties prefer the offset closest to 0


def run_file(model, fold, seed=TRAIN_SEED):
    return RUNS / f"ML-{model}_f{fold}_s{seed}.npz"


def expected_config(model, seed, negw):
    """The settings a saved run of this model must have."""
    return {**DEFAULTS, "negw": negw, **ALL_MODELS[model], "seed": seed}


def is_valid(path, model, fold, train, test=None, seed=TRAIN_SEED):
    """A saved run is used only if its settings, fold and test items match the current ones."""
    if not path.exists():
        return False
    from .data import neg_weight
    z = np.load(path)
    old, new = {**DEFAULTS, **json.loads(str(z["config_json"]))}, expected_config(model, seed, neg_weight(train))
    keys = ("model", "lr", "epochs", "views", "bs", "seed", "quick", "both_directions", "langs")
    return (all(old.get(k) == new.get(k) for k in keys) and abs(old["negw"] - new["negw"]) < 1e-9
            and list(z["val_ids"]) == item_ids(train[train.fold == fold])
            and (test is None or ("test_ids" in z and list(z["test_ids"]) == item_ids(test))))


def complete_models(train, test=None, models=MODELS, seed=TRAIN_SEED):
    """Models with all folds, and the missing folds of the others."""
    missing = {m: [k for k in range(N_FOLDS) if not is_valid(run_file(m, k, seed), m, k, train, test, seed)] for m in models}
    return [m for m in models if not missing[m]], {m: k for m, k in missing.items() if k}


def gather(model, part, train=None, orders=("fw", "bw"), folds=range(N_FOLDS), seed=TRAIN_SEED):
    """Log-probabilities summed over the input orders.

    part="val": out-of-fold predictions of the training items. "dev"/"test": mean of the fold models.
    """
    z = {k: np.load(run_file(model, k, seed)) for k in folds}
    read = lambda f: sum(f[f"{part}_{o}"] for o in orders) * 2 / len(orders)     # same scale for one or two orders
    if part != "val":
        return np.mean([read(f) for f in z.values()], 0)
    s = np.zeros((len(train), 4))
    for k, f in z.items():
        s[(train.fold == k).values] = read(f)
    return s


def scores(S, weights):
    return sum(w * S[m] for m, w in weights.items()) / sum(weights.values())


def combine(S, weights, offset):
    """Weighted mean of the models, plus an offset on the NEG score, then the best label."""
    return (scores(S, weights) + np.array([0, 0, 0, offset])).argmax(1)


def choose(S, d, tune_offset=True):
    """Model weights (0, 1 or 2) and NEG offset with the best mean Weighted F1 on training items d."""
    models, best = list(S), (-1, None, None)
    for w in itertools.product((1, 0, 2), repeat=len(models)):
        if set(w) <= {0, 2}:                                 # (0, 0) is empty; (2, 2) and (2, 0) repeat (1, 1) and (1, 0)
            continue
        weights = {m: x for m, x in zip(models, w) if x}
        for o in OFFSETS if tune_offset else [0.0]:
            f = mean_f1(d, combine(S, weights, o))
            if f > best[0] + 1e-9:
                best = (f, weights, float(o))
    return best[1], best[2]


def cross_fit(S, train, **kw):
    """Predictions for every training item with weights and offset chosen on the other folds."""
    p = np.zeros(len(train), int)
    for k in range(N_FOLDS):
        held = (train.fold == k).values
        w, o = choose({m: s[~held] for m, s in S.items()}, train[~held], **kw)
        p[held] = combine({m: s[held] for m, s in S.items()}, w, o)
    return p
