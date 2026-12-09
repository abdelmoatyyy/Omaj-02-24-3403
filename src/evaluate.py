"""Reproduce every reported result from the saved predictions in runs/ (CPU, a few minutes).

Writes results/, submissions/, the data of the project page (docs/data/site.json) and the tables in README.md.
Usage: python -m src.evaluate
"""
import json
import os
import re
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

from . import figures
from .baselines import predict_all
from .config import (ABLATIONS, EXTRA_SEEDS, LABELS, METRICS, MODELS, N_FOLDS, NEG, RESULTS, ROOT, SITE, SUBMISSIONS, TASK_REPO,
                     TRACKS, TRAIN_SEED)
from .data import load, load_test
from .ensemble import choose, combine, complete_models, cross_fit, gather, scores
from .metrics import bootstrap_f1, confusion, mean_f1, score, score_tracks, weighted_f1

LANGS = ["en", "es", "eu"]


def ablation(train, dev, models):
    """Change one thing at a time. Weights and offset are re-chosen on training data for every variant."""
    S = {o: {m: gather(m, "val", train, orders=o) for m in models} for o in (("fw", "bw"), ("fw",))}
    D = {o: {m: gather(m, "dev", orders=o) for m in models} for o in S}
    both, one = ("fw", "bw"), ("fw",)
    variants = [("Full system", both, models, True)]
    variants += [(f"Without {MODELS[m]['name']}", both, [x for x in models if x != m], True) for m in models if len(models) > 1]
    variants += [("One input order instead of two", one, models, True), ("No NEG offset", both, models, False)]
    rows = []
    for name, o, use, tune in variants:
        s, d = {m: S[o][m] for m in use}, {m: D[o][m] for m in use}
        cv, (w, b) = cross_fit(s, train, tune_offset=tune), choose(s, train, tune_offset=tune)
        row = {"variant": name}
        for part, frame, p in (("CV", train, cv), ("dev", dev, combine(d, w, b))):
            row.update({f"{part} {m}": v for m, v in zip(METRICS, np.mean(list(score_tracks(frame, p).values()), 0))})
            row[f"{part} NEG recall"] = float((p[frame.y == NEG] == NEG).mean())
        rows.append(row)
    # the same system built from one training fold instead of the mean of five
    w, b = choose(S[both], train)
    single = []
    for k in range(N_FOLDS):
        p = combine({m: gather(m, "dev", folds=[k]) for m in models}, w, b)
        single.append([*np.mean(list(score_tracks(dev, p).values()), 0), (p[dev.y == NEG] == NEG).mean()])
    mean, sd = np.mean(single, 0), np.std(single, 0, ddof=1)
    rows.append({"variant": "One fold model instead of five (mean of 5)",
                 **{f"dev {m}": v for m, v in zip([*METRICS, "NEG recall"], mean)}, "dev Weighted F1 sd": sd[0]})
    return pd.DataFrame(rows)


def mean_scores(d, p):
    return [float(v) for v in np.mean(list(score_tracks(d, p).values()), 0)]


def training_ablation(train, dev):
    """XLM-R large alone, trained with exactly one change. Same decoding for all: both orders, no NEG offset."""
    names = {"xlmr": "XLM-R large as in the system", **{m: n for m, (n, _) in ABLATIONS.items()}}
    done, _ = complete_models(train, None, models=list(names))
    rows = []
    for m, name in names.items():
        row = {"Variant": name}
        if m not in done:
            rows.append({**row, "Status": f"not trained yet (`python -m src.train --models {m}`)"})
            continue
        cv, p = gather(m, "val", train).argmax(1), gather(m, "dev").argmax(1)
        row.update({"CV Weighted F1": mean_scores(train, cv)[0], **{f"Dev {k}": v for k, v in zip(METRICS, mean_scores(dev, p))},
                    **{f"Dev F1 {TRACKS[t]}": v[0] for t, v in score_tracks(dev, p).items()}, "Status": "done"})
        rows.append(row)
    return pd.DataFrame(rows)


def seed_study(train, dev):
    """The two-encoder ensemble trained with different seeds, each with its own weights and offset."""
    rows = []
    for s in [TRAIN_SEED, *EXTRA_SEEDS]:
        done, _ = complete_models(train, None, models=["xlmr", "mdeberta"], seed=s)
        if len(done) < 2:
            rows.append({"Seed": s, "Status": f"not trained yet (`python -m src.train --models xlmr mdeberta --seeds {s}`)"})
            continue
        O, D = {m: gather(m, "val", train, seed=s) for m in done}, {m: gather(m, "dev", seed=s) for m in done}
        w, o = choose(O, train)
        rows.append({"Seed": s, "CV Weighted F1": mean_f1(train, cross_fit(O, train)),
                     **{f"Dev {k}": v for k, v in zip(METRICS, mean_scores(dev, combine(D, w, o)))},
                     **{f"Dev F1 {MODELS[m]['name']} alone": mean_f1(dev, D[m].argmax(1)) for m in done}, "Status": "done"})
    df = pd.DataFrame(rows)
    ok = df[df.Status == "done"]
    if len(ok) >= 2:
        num = ok.drop(columns=["Seed", "Status"])
        df = pd.concat([df, pd.DataFrame([{"Seed": "mean", **num.mean()}, {"Seed": "standard deviation", **num.std(ddof=1)}])],
                       ignore_index=True)
    return df


def official_baselines():
    """The organisers' baselines as they publish them (on the trial data)."""
    js = json.load(open(TASK_REPO / "trial_data" / "baselines" / "baseline_summary.json"))
    rows = []
    for name, tracks in js["systems"].items():
        for t in TRACKS:
            v = tracks[f"track{t}"]
            rows.append({"Baseline": name.capitalize(), "Track": TRACKS[t], "Weighted F1": v["weighted_f1"],
                         "SoftCons": v["soft_cons"], "HardCons": v["hard_cons"]})
    return pd.DataFrame(rows)


def error_analysis(dev, p):
    """Numbers and examples of what goes wrong on dev."""
    d = dev.assign(pred=p, predicted=[LABELS[i] for i in p], wrong=p != dev.y)
    kinds = {"true NEG, predicted a relation": (d.y == NEG) & (d.pred != NEG), "true relation, predicted NEG": (d.y != NEG) & (d.pred == NEG),
             "equivalence confused with entailment": (d.y != NEG) & (d.pred != NEG) & (d.y != d.pred) & ((d.y == 0) | (d.pred == 0)),
             "wrong direction (FWD and BWD swapped)": d.y.isin([1, 2]) & d.pred.isin([1, 2]) & (d.y != d.pred)}
    table = pd.DataFrame({TRACKS[t]: {k: int((m & (d.track == t)).sum()) for k, m in kinds.items()} for t in TRACKS})
    mono = d[(d.track < 4) & (d.orient == "original")]
    n_wrong = mono.groupby("pair_id").wrong.sum()
    hard = mono[(mono.track == 1) & mono.pair_id.isin(n_wrong[n_wrong == 3].index)]
    hard = hard[["pair_id", "text1", "text2", "label", "predicted"]].reset_index(drop=True)
    return d, table, hard, n_wrong


def write_submission(d, p, path, template=None, description=None):
    stamp = lambda name: zipfile.ZipInfo(name, (2027, 1, 1, 0, 0, 0))       # fixed date: the same predictions give the same file
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for t in sorted(d.track.unique()):
            m = (d.track == t).values
            sub = pd.DataFrame({"instance_id": d.instance_id[m], "label": [LABELS[i] for i in p[m]]})
            if template:
                order = pd.read_csv(str(template).format(t=t)).instance_id
                sub = sub.set_index("instance_id").loc[order].reset_index()
                assert len(sub) == m.sum()
            f = SUBMISSIONS / f"{path.stem.removeprefix('submission_')}_track{t}.csv"
            sub.to_csv(f, index=False)
            z.writestr(stamp(f"track{t}_predictions.csv"), f.read_bytes(), zipfile.ZIP_DEFLATED)
        if description:
            z.writestr(stamp("description.txt"), description)


def official_scores(track, predictions):
    out = (ROOT / "work" / f"official_track{track}").resolve()
    cmd = [sys.executable, "-m", "evaluation_functions", "--gold", f"final_data/dev/dico_nli_dev_track{track}_reference.csv",
           "--predictions", str(predictions.resolve()), "--output-dir", str(out)]
    subprocess.run(cmd, cwd=TASK_REPO, check=True, capture_output=True)
    s = dict(re.findall(r"(\w+):\s*([0-9.]+)", (out / "scores.txt").read_text()))
    return [float(s[k]) for k in ("weighted_f1", "soft_cons", "hard_cons")]


def site_points(dev, models, weights):
    """Probabilities of every dev pair in both reading orders, for the 3D view of the project page."""
    T, r3 = 3.0, lambda a: [round(float(v), 3) for v in a]     # T softens the probabilities so that points spread out

    def softmax(s):
        e = np.exp((s - s.max(1, keepdims=True)) / T)
        return e / e.sum(1, keepdims=True)
    fw = scores({m: gather(m, "dev", orders=("fw",)) for m in models}, weights)
    bw = scores({m: gather(m, "dev", orders=("bw",)) for m in models}, weights)
    out = {}
    for t in (1, 2, 3):
        m = ((dev.track == t) & (dev.orient == "original")).values
        given, swapped, both = softmax(fw[m]), softmax(bw[m])[:, [0, 2, 1, 3]], softmax((fw[m] + bw[m]) / 2)
        out[TRACKS[t]] = [{"a": a, "b": b, "y": int(y), "given": r3(g), "swapped": r3(s), "both": r3(c)} for a, b, y, g, s, c in
                          zip(dev.text1[m], dev.text2[m], dev.y[m], given, swapped, both)]
    return out


def markdown(df, digits=3):
    f = lambda v: "" if isinstance(v, float) and np.isnan(v) else f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(f(v) for v in row) + " |" for row in df.itertuples(index=False)])


def update_readme(blocks):
    path = ROOT / "README.md"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    for name, body in blocks.items():
        text = re.sub(rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)", lambda m: f"{m[1]}{body}\n{m[2]}", text, flags=re.S)
    path.write_text(text, encoding="utf-8")


def main():
    for d in (RESULTS, SUBMISSIONS, SITE / "data"):
        d.mkdir(parents=True, exist_ok=True)
    train, dev = load()
    test = load_test()
    models, missing = complete_models(train, test)
    assert models, "no model has all its folds in runs/"
    names = {m: MODELS[m]["name"] for m in MODELS}
    print("models used:", [names[m] for m in models], "| incomplete, not used:", {names[m]: k for m, k in missing.items()})

    # the system: weights and offset come from out-of-fold training predictions only
    OOF, DEV = {m: gather(m, "val", train) for m in models}, {m: gather(m, "dev") for m in models}
    weights, offset = choose(OOF, train)
    cv, p = cross_fit(OOF, train), combine(DEV, weights, offset)
    print("weights:", {names[m]: w for m, w in weights.items()}, "| NEG offset:", offset)

    # scores of every system
    preds = {**predict_all(train, dev), **{names[m]: DEV[m].argmax(1) for m in models}, "Ensemble": p}
    dev_scores = {n: score_tracks(dev, q) for n, q in preds.items()}
    cv_scores = {**{names[m]: score_tracks(train, OOF[m].argmax(1)) for m in models}, "Ensemble": score_tracks(train, cv)}
    all_rows = [{"system": n, "split": split, "track": TRACKS[t], **dict(zip(METRICS, v))}
                for split, table in (("CV", cv_scores), ("dev", dev_scores)) for n, r in table.items() for t, v in r.items()]
    pd.DataFrame(all_rows).round(4).to_csv(RESULTS / "scores_all_systems.csv", index=False)
    final = pd.DataFrame([{"Track": TRACKS[t], "CV F1": cv_scores["Ensemble"][t][0], **{f"Dev {m}": v for m, v in zip(METRICS, dev_scores["Ensemble"][t])},
                           "lo": bootstrap_f1(dev[dev.track == t], p[(dev.track == t).values])[0],
                           "hi": bootstrap_f1(dev[dev.track == t], p[(dev.track == t).values])[1]} for t in TRACKS])
    ab = ablation(train, dev, models)
    ab.round(4).to_csv(RESULTS / "ablation.csv", index=False)
    tab, seeds, ob = training_ablation(train, dev), seed_study(train, dev), official_baselines()
    tab.round(4).to_csv(RESULTS / "training_ablation.csv", index=False)
    seeds.round(4).to_csv(RESULTS / "seeds.csv", index=False)
    ob.round(4).to_csv(RESULTS / "official_baselines_trial.csv", index=False)
    d, errors, hard, n_wrong = error_analysis(dev, p)
    errors.rename_axis("error type").to_csv(RESULTS / "error_types.csv")
    hard.to_csv(RESULTS / "hard_pairs.csv", index=False)
    d[["track", "instance_id", "text1", "text2", "label", "predicted"]].to_csv(RESULTS / "dev_predictions.csv", index=False)

    # figures
    by_lang = [[weighted_f1(dev.y.values[m], p[m]) for b in LANGS for m in [((dev.text1_lang == a) & (dev.text2_lang == b)).values]] for a in LANGS]
    figures.data_overview(train, dev)
    figures.learning_curves(models)
    figures.neg_offset(train, OOF, weights, offset)
    figures.results(dev_scores)
    figures.confusions(dev, p)
    figures.language_pairs(by_lang)

    # submissions, checked with the official scorer
    template = TASK_REPO / "final_data" / "dev" / "dico_nli_dev_track{t}_submission_template.csv"
    write_submission(dev, p, SUBMISSIONS / "submission_dev.zip", template)
    for t in TRACKS:
        assert np.allclose(official_scores(t, SUBMISSIONS / f"dev_track{t}.csv"), dev_scores["Ensemble"][t], atol=1e-6)
    print("official scorer gives the same dev scores on all four tracks")
    if test is not None:
        used = ", ".join(f"{MODELS[m]['model']} (weight {w})" for m, w in weights.items())
        description = (f"Team name: {os.environ.get('TEAM_NAME', 'TODO')}\nContact email: {os.environ.get('CONTACT_EMAIL', 'TODO')}\n"
                       f"System: ensemble of fine-tuned open-weight models, no API models. Models: {used}\n"
                       f"Training: official training data of all four tracks, both directions of each pair, {N_FOLDS}-fold cross-validation grouped by pair.\n"
                       f"Selection: model weights and NEG offset ({offset}) chosen on out-of-fold Weighted F1.\n"
                       "External data: the encoder checkpoints were fine-tuned by their authors on public NLI data. No PhrasIS data and no dev data used for training.\n"
                       "Independence: each item is predicted from its own two phrases only, scored in both input orders.\n")
        write_submission(test, combine({m: gather(m, "test") for m in models}, weights, offset), SUBMISSIONS / "submission_test.zip", description=description)
        print("wrote submissions/submission_test.zip")

    # summary for checking, the README and the project page
    mean = lambda s: [float(v) for v in np.mean(list(s.values()), 0)]
    summary = {"models": [names[m] for m in models], "incomplete": {names[m]: k for m, k in missing.items()},
               "weights": {names[m]: w for m, w in weights.items()}, "neg_offset": offset,
               "cv_mean_f1": mean_f1(train, cv), "dev_mean_f1": mean_f1(dev, p),
               "dev": {TRACKS[t]: dict(zip(METRICS, v)) for t, v in dev_scores["Ensemble"].items()},
               "baselines_dev_mean_f1": {n: mean(dev_scores[n])[0] for n in ("Random", "Majority", "TF-IDF")}}
    json.dump(summary, open(RESULTS / "summary.json", "w"), indent=2)

    short = ab.rename(columns={"variant": "Variant"})
    main_table = pd.DataFrame({"Track": final.Track, "CV F1": final["CV F1"], "**Dev F1**": final["Dev Weighted F1"],
                               "95% interval": [f"{a:.3f}–{b:.3f}" for a, b in zip(final.lo, final.hi)],
                               "Dev SoftCons": final["Dev SoftCons"], "Dev HardCons": final["Dev HardCons"]})
    main_table.loc[4] = ["**Mean of 4 tracks**", final["CV F1"].mean(), final["Dev Weighted F1"].mean(), "", final["Dev SoftCons"].mean(), final["Dev HardCons"].mean()]
    systems = pd.DataFrame([{"System": n, **{TRACKS[t]: r[t][0] for t in TRACKS}, "Mean": mean(r)[0]} for n, r in dev_scores.items()])
    status = "**Models in these results:** " + ", ".join(f"{names[m]} (weight {w})" for m, w in weights.items()) + f". NEG offset {offset:+.2f}."
    if missing:
        status += " **Not included yet:** " + ", ".join(f"{names[m]} (training folds {', '.join(map(str, k))} missing)" for m, k in missing.items()) + "."
    update_readme({"STATUS": status, "RESULTS": markdown(main_table), "SYSTEMS": markdown(systems),
                   "ABLATION": markdown(short[["Variant", "CV Weighted F1", "dev Weighted F1", "dev SoftCons", "dev HardCons", "dev NEG recall"]]),
                   "TRAINING_ABLATION": markdown(tab.drop(columns="Status") if (tab.Status == "done").all() else tab),
                   "SEEDS": markdown(seeds.drop(columns="Status") if (seeds.Status.dropna() == "done").all() else seeds),
                   "OFFICIAL_BASELINES": markdown(ob.pivot(index="Baseline", columns="Track", values="Weighted F1")[list(TRACKS.values())].reset_index()),
                   "ERRORS": markdown(errors.reset_index().rename(columns={"index": "Error type"})),
                   "EXAMPLES": markdown(hard.groupby("label").head(2)[["text1", "text2", "label", "predicted"]].rename(columns={"text1": "Phrase 1", "text2": "Phrase 2", "label": "True label", "predicted": "Predicted"}))})

    conf = {TRACKS[t]: confusion(dev.y.values[m], p[m]).tolist() for t in TRACKS for m in [(dev.track == t).values]}
    site = {"status": {"models": summary["models"], "incomplete": list(summary["incomplete"]), "offset": offset},
            "systems": json.loads(systems.round(8).to_json(orient="records")), "final": json.loads(final.round(8).to_json(orient="records")),
            "ablation": json.loads(ab.round(8).to_json(orient="records")),
            "training_ablation": json.loads(tab.round(8).to_json(orient="records")), "seeds": json.loads(seeds.round(8).to_json(orient="records")), "errors": json.loads(errors.reset_index().to_json(orient="records")),
            "confusion": conf, "by_language": np.round(by_lang, 4).tolist(), "hard_pairs": len(hard), "dev_pairs": int(dev.pair_id.nunique()),
            "hard_examples": json.loads(hard.groupby("label").head(2).to_json(orient="records")), "points": site_points(dev, models, weights)}
    json.dump(site, open(SITE / "data" / "site.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print(f"mean Weighted F1 of the 4 tracks: CV {summary['cv_mean_f1']:.4f}, dev {summary['dev_mean_f1']:.4f}")


if __name__ == "__main__":
    main()
