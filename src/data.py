"""Download the official data, load it, and build the cross-validation folds."""
import re
import subprocess

import numpy as np
import pandas as pd

from .config import (FOLD_SEED, LABELS, N_FOLDS, NEG, TASK_COMMIT, TASK_REPO, TASK_URL, TEST_DIR, TRACKS)


def ensure_task_repo():
    """Clone the official repository once and check out the fixed version."""
    if not TASK_REPO.exists():
        subprocess.run(["git", "clone", "-q", TASK_URL, str(TASK_REPO)], check=True)
    subprocess.run(["git", "checkout", "-q", TASK_COMMIT], cwd=TASK_REPO, check=True)


def _read(split):
    frames = []
    for t in TRACKS:
        path = TASK_REPO / "final_data" / split / f"dico_nli_{split}_track{t}_reference.csv"
        d = pd.read_csv(path, keep_default_na=False)
        d["track"], d["y"] = t, d.label.map(LABELS.index)
        d["orient"] = d.instance_id.str.split("__").str[-1]   # "original" or the reversed version
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def load():
    """Return train (with a "fold" column) and dev, all four tracks in one table each."""
    ensure_task_repo()
    train, dev = _read("train"), _read("dev")
    assert not set(train.pair_id) & set(dev.pair_id), "train and dev share pairs"

    # All tracks contain the same phrase pairs, so folds are made by pair: no version of a
    # validation pair is ever seen in training. Folds are balanced by relation.
    pairs = train[train.track == 1].drop_duplicates("pair_id")[["pair_id", "y"]].copy()
    pairs["group"] = pairs.y.map({0: "EQ", 1: "ENT", 2: "ENT", 3: "NEG"})
    rng, fold_of = np.random.default_rng(FOLD_SEED), {}
    for _, g in pairs.groupby("group"):
        ids = g.pair_id.values[rng.permutation(len(g))]
        fold_of.update({p: i % N_FOLDS for i, p in enumerate(ids)})
    train["fold"] = train.pair_id.map(fold_of)
    return train, dev


def training_pairs(train):
    """One row per pair with phrase 1 (a_*) and phrase 2 (b_*) in every language."""
    orig = train[(train.orient == "original") & (train.track < 4)]
    pairs = orig.drop_duplicates("pair_id").set_index("pair_id")[["y", "fold"]]
    for lang, g in orig.groupby("text1_lang"):
        g = g.set_index("pair_id")
        pairs[f"a_{lang}"], pairs[f"b_{lang}"] = g.text1, g.text2
    return pairs.reset_index()


def neg_weight(train):
    """Loss weight of NEG that makes the label mix of training pairs match the scored items.

    A reversible pair is scored as two items, a NEG pair as one.
    """
    en = train[train.track == 1]
    item, pair = (en.y == NEG).mean(), (en.drop_duplicates("pair_id").y == NEG).mean()
    return float((item / (1 - item)) / (pair / (1 - pair)))


def load_test():
    """Return the unlabelled test items, or None while they are not released."""
    frames = []
    for t in TRACKS:
        files = [f for f in sorted(TEST_DIR.rglob(f"dico_nli_test_track{t}*.csv"))
                 if not re.search("template|reference|gold", f.name)] if TEST_DIR.exists() else []
        if files:
            d = pd.read_csv(files[0], keep_default_na=False)[["instance_id", "text1", "text2"]]
            frames.append(d.assign(track=t))
    return pd.concat(frames, ignore_index=True) if frames else None


def item_ids(d):
    return [f"{t}|{i}" for t, i in zip(d.track, d.instance_id)]
