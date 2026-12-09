"""All figures of the README and the project page."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import METRICS, MODELS, N_FOLDS, NEG, RESULTS, SHORT, TRACKS
from .ensemble import combine, run_file
from .metrics import confusion, score_tracks

COLORS = {"TF-IDF": "#b5b5b5", "XLM-R large": "#2a6f97", "mDeBERTa base": "#d98032", "Ensemble": "#111111"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def _save(fig, name):
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "figures" / f"{name}.png", metadata={"Software": None})
    plt.close(fig)


def _heat(ax, M, xl, yl, lo, hi):
    ax.imshow(M, cmap="Blues", vmin=lo, vmax=hi)
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > lo + .6 * (hi - lo) else "black")
    ax.set_xticks(range(len(xl)), xl)
    ax.set_yticks(range(len(yl)), yl)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def data_overview(train, dev):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.2))
    for i, (name, d, c) in enumerate([("train", train, "#2a6f97"), ("dev", dev, "#9cc4dc")]):
        share = d[d.track == 1].y.value_counts(normalize=True).sort_index() * 100
        a.bar(np.arange(4) + (i - .5) * .38, share, .38, label=name, color=c)
    a.set_xticks(range(4), SHORT)
    a.set(ylabel="% of items", title="Label balance (the same in every track)", ylim=(0, 36))
    a.legend(loc="upper center", ncol=2)
    for t, c in zip((1, 2, 3), ["#2a6f97", "#d98032", "#5b8c5a"]):
        n = train[(train.track == t) & (train.orient == "original")]
        words = np.concatenate([n.text1.str.split().str.len(), n.text2.str.split().str.len()]).clip(max=10)
        b.plot(range(1, 11), [(words == w).mean() * 100 for w in range(1, 11)], marker="o", ms=4, label=TRACKS[t], color=c)
    b.set_xticks(range(1, 11), [*range(1, 10), "10+"])
    b.set(xlabel="words per phrase", ylabel="% of phrases", title="Phrases are short in every language")
    b.legend()
    fig.tight_layout()
    _save(fig, "data")


def learning_curves(models):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for m in models:
        H = [[e["mean_wf1"] for e in json.loads(str(np.load(run_file(m, k))["hist_json"]))] for k in range(N_FOLDS)]
        name, n = MODELS[m]["name"], min(map(len, H))
        for h in H:
            ax.plot(range(1, len(h) + 1), h, color=COLORS[name], alpha=.25, lw=1)
        ax.plot(range(1, n + 1), np.mean([h[:n] for h in H], 0), color=COLORS[name], marker="o", lw=2.2, label=name)
    ax.set_xticks(range(1, 6))
    ax.set(xlabel="epoch", ylabel="validation Weighted F1\n(mean of 4 tracks)", title="Thin lines are folds, thick lines their mean")
    ax.legend(loc="lower right")
    _save(fig, "learning_curves")


def neg_offset(train, S, weights, offset):
    xs, rows = np.arange(-6, 6.01, 0.5), []
    for o in xs:
        p = combine(S, weights, o)
        s = np.mean(list(score_tracks(train, p).values()), 0)
        rows.append([s[0], s[2], (p[train.y == NEG] == NEG).mean()])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for c, (name, col) in zip(np.array(rows).T, [("Weighted F1", "#111111"), ("HardCons", "#2a6f97"), ("NEG recall", "#c0504d")]):
        ax.plot(xs, c, color=col, lw=2, label=name)
    ax.axvline(offset, color="grey", ls="--", lw=1)
    ax.text(offset + .15, ax.get_ylim()[0], "chosen", color="grey", va="bottom")
    ax.set(xlabel="offset added to the NEG score", ylabel="out-of-fold score (mean of 4 tracks)", title="Predicting NEG more often costs consistency")
    ax.legend(loc=(.02, .42))
    _save(fig, "neg_offset")


def results(dev_scores):
    show = {k: v for k, v in dev_scores.items() if k in COLORS}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for i, (ax, metric) in enumerate(zip(axes, METRICS)):
        for j, (name, r) in enumerate(show.items()):
            x = np.arange(4) + (j - (len(show) - 1) / 2) * .14
            ax.plot(x, [r[t][i] for t in TRACKS], "D" if name == "Ensemble" else "o", ms=7, color=COLORS[name], label=name)
        ax.set_xticks(range(4), TRACKS.values())
        ax.set_title(metric)
        ax.grid(axis="y", alpha=.3)
    axes[0].set_ylabel("dev score")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(show), bbox_to_anchor=(.5, -.08))
    fig.tight_layout()
    _save(fig, "results")


def confusions(dev, p):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, t in zip(axes, TRACKS):
        m = (dev.track == t).values
        M = confusion(dev.y.values[m], p[m])
        _heat(ax, M / M.sum(1, keepdims=True), SHORT, SHORT, 0, 1)
        ax.set(title=TRACKS[t], xlabel="predicted")
    axes[0].set_ylabel("true label")
    fig.suptitle("Share of each true label", x=.01, ha="left")
    fig.tight_layout()
    _save(fig, "confusion")


def language_pairs(F):
    names = ["English", "Spanish", "Basque"]
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    _heat(ax, np.array(F), names, names, .72, .88)
    ax.set(xlabel="language of phrase 2", ylabel="language of phrase 1", title="Weighted F1 by language pair")
    _save(fig, "language_pairs")
