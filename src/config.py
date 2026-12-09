"""Paths, labels, seeds and model settings used by every script."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASK_REPO = ROOT / "SemEval-2027-Task-2-DiCo-NLI"            # official data and scorer, cloned by src/data.py
TASK_URL = "https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI"
TASK_COMMIT = "2c3e909bfa263a583976d30e2f3fcfc43fedff20"     # fixed version of the data and scorer
RUNS, RESULTS, SUBMISSIONS, SITE = ROOT / "runs", ROOT / "results", ROOT / "submissions", ROOT / "docs"
WORK = ROOT / "work"                                         # temporary files of a training run
TEST_DIR = Path(os.environ.get("TEST_DIR", ROOT / "test_data"))

LABELS = ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]
SHORT = ["EQ", "FWD", "BWD", "NEG"]
NEG = 3
TRACKS = {1: "English", 2: "Spanish", 3: "Basque", 4: "Mixed"}
METRICS = ["Weighted F1", "SoftCons", "HardCons"]

N_FOLDS, FOLD_SEED, TRAIN_SEED, BASELINE_SEED = 5, 0, 13, 2027
EXTRA_SEEDS = [14, 15]          # repeat runs of the two encoders, to measure seed variation

# "views" = language versions of each pair seen per epoch (half same-language, half cross-language)
MODELS = {
    "xlmr": {"name": "XLM-R large", "model": "joeddav/xlm-roberta-large-xnli", "lr": 1e-5, "fp16": True,
             "epochs": 5, "views": 4, "patience": 2, "bs": 16, "max_len": 64},
    "mdeberta": {"name": "mDeBERTa base", "model": "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
                 "lr": 2e-5, "fp16": False, "epochs": 5, "views": 4, "patience": 2, "bs": 16, "max_len": 64},
}
for _m in MODELS.values():
    _m.update(seed=TRAIN_SEED, quick=False)

# Training ablations: XLM-R large with exactly one change. Not part of the final system.
ABLATIONS = {
    "xlmr-nonli": ("Without NLI pre-training (plain XLM-R large)", {"model": "FacebookAI/xlm-roberta-large"}),
    "xlmr-oneway": ("Without the reversed copy of each pair", {"both_directions": False}),
    "xlmr-english": ("Trained on English pairs only", {"langs": ["en"], "views": 1}),
    "xlmr-negw1": ("NEG loss weight 1.0 instead of 0.5", {"negw": 1.0}),
}
DEFAULTS = {"both_directions": True, "langs": ["en", "es", "eu"]}   # also the values of runs saved before these options existed
ALL_MODELS = {**MODELS, **{k: {**MODELS["xlmr"], **change, "name": name} for k, (name, change) in ABLATIONS.items()}}
