# DiCo-NLI: directional entailment between short phrases

Our system for [SemEval-2027 Task 2, DiCo-NLI](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/), all four tracks: English, Spanish, Basque and Mixed.

Given two phrases, the system predicts one of four relations. If the phrases are swapped, the answer must change to match.

| Label | Meaning | Example |
|---|---|---|
| `EQUIVALENCE` (EQ) | same meaning | are seated / sitting |
| `FORWARD_ENTAILMENT` (FWD) | phrase 1 implies phrase 2 | ballistic missiles / missiles |
| `BACKWARD_ENTAILMENT` (BWD) | phrase 2 implies phrase 1 | missiles / ballistic missiles |
| `NEGATIVE_OTHER` (NEG) | anything else | on Monday / on Thursday |

**Contents:** [Quick start](#quick-start) · [Results](#results) · [Method](#method) · [Ablation](#ablation) · [Seeds](#seed-variation) · [Error analysis](#error-analysis) · [Reproducibility](#reproducibility) · [Repository](#repository) · [Team](#team-and-contributions) · [Rules and limitations](#rules-and-limitations) · [AI use](#use-of-ai-assistants) · [External resources](#external-resources)

**Project page with an interactive 3D view of the predictions:** see the `docs/` folder, published with GitHub Pages.

## Quick start

```bash
bash reproduce.sh
```

This takes a few minutes on a CPU. It creates a virtual environment, downloads the official data, rebuilds every table and figure from the saved model predictions in `runs/`, and checks the numbers. It must end with `REPRODUCED`.

## Results

<!-- STATUS -->
**Models in these results:** XLM-R large (weight 1), mDeBERTa base (weight 1). NEG offset +1.00.
<!-- /STATUS -->

### Development set

<!-- RESULTS -->
| Track | CV F1 | **Dev F1** | 95% interval | Dev SoftCons | Dev HardCons |
|---|---|---|---|---|---|
| English | 0.826 | 0.843 | 0.810–0.877 | 0.903 | 0.866 |
| Spanish | 0.829 | 0.824 | 0.783–0.859 | 0.924 | 0.856 |
| Basque | 0.812 | 0.797 | 0.755–0.835 | 0.892 | 0.819 |
| Mixed | 0.782 | 0.778 | 0.743–0.808 | 0.878 | 0.798 |
| **Mean of 4 tracks** | 0.812 | 0.810 |  | 0.899 | 0.835 |
<!-- /RESULTS -->

- **CV F1** is the cross-validated Weighted F1 on the training data. Model weights and the NEG offset are chosen on four folds and scored on the fifth.
- **Dev** was not used for training, or to choose epochs, model weights or the NEG offset. The 95% interval is a bootstrap over phrase pairs.
- `src/evaluate.py` checks our scores against the official scorer on all four tracks.

### Test set

The official evaluation phase runs from 10 to 31 January 2027, after this project's deadline, so we report no test scores and no leaderboard rank. Test labels are hidden from participants. The development set, never used for training or for any choice, is our estimate of test performance. When the test phrases are released, the steps under [Test-phase submission](#test-phase-submission) produce the submission file in the official format.

### Comparison with baselines (dev, Weighted F1)

<!-- SYSTEMS -->
| System | English | Spanish | Basque | Mixed | Mean |
|---|---|---|---|---|---|
| Random | 0.280 | 0.262 | 0.256 | 0.243 | 0.260 |
| Majority | 0.129 | 0.129 | 0.129 | 0.129 | 0.129 |
| TF-IDF | 0.581 | 0.555 | 0.584 | 0.518 | 0.559 |
| XLM-R large | 0.837 | 0.812 | 0.787 | 0.757 | 0.798 |
| mDeBERTa base | 0.839 | 0.810 | 0.786 | 0.770 | 0.801 |
| Ensemble | 0.843 | 0.824 | 0.797 | 0.778 | 0.810 |
<!-- /SYSTEMS -->

Random and majority are the organisers' baselines, computed by us on dev in the same way. TF-IDF is a logistic regression on character n-grams of both phrases and their difference. The single models use no NEG offset.

The organisers publish their official baselines on the trial data only. As published (`trial_data/baselines/baseline_summary.json` of the task repository), Weighted F1:

<!-- OFFICIAL_BASELINES -->
| Baseline | English | Spanish | Basque | Mixed |
|---|---|---|---|---|
| Majority | 0.150 | 0.150 | 0.150 | 0.150 |
| Random | 0.270 | 0.255 | 0.226 | 0.254 |
<!-- /OFFICIAL_BASELINES -->

![Dev scores of every system](results/figures/results.png)

## Method

### Why this design

| Choice | Reason | Evidence in this repository |
|---|---|---|
| Encoders already trained on NLI | Only 1,760 labelled pairs. Models that already know entailment need less data. | Without NLI pre-training, dev F1 drops by 0.037 (training ablation). |
| One model for all languages | The four tracks share their pairs, so each language adds views of the same meaning. The Mixed track needs cross-language pairs in training. | Training on English only costs 0.060 dev F1, and 0.155 on Mixed (training ablation). The largest effect we measured. |
| Training on both directions | The task scores both orders of a pair, so the model should see both. | A small gain: 0.007 dev F1, consistency unchanged (training ablation). |
| Reading both orders at prediction time | Forces the two answers for a pair to agree, which is what SoftCons and HardCons measure. | With one order, SoftCons drops by 0.047 and HardCons by 0.035: the largest effect on consistency. |
| An ensemble of different models | XLM-R and mDeBERTa have different pre-training and make different errors. | Leaving out one model costs the ensemble 0.008 to 0.012 dev F1. |
| Choices made on training folds only | Dev stays a fair estimate of test performance. | Mean cross-fitted CV F1 and mean dev F1 differ by 0.002. |

### Steps


1. **Joint multilingual training.** The four tracks contain the same 1,760 training pairs in three languages and six cross-language combinations. Each model is trained on all of them together.
2. **Two-direction loss.** Every step contains each pair and its reverse. The label is reversed too: FWD and BWD swap, EQ and NEG stay.
3. **Matched label mix.** NEG has loss weight 0.5, because a reversible pair is scored as two items and a NEG pair as one.
4. **Two-order decoding.** Each item is read in the given order and with the phrases swapped. The log-probabilities are mapped back and added. Only the item's own two phrases are used.
5. **Ensemble.** We average the five fold models of each model, then the models, and add one offset to the NEG score. The weights (0, 1 or 2) and the offset are the same for all tracks and are chosen on out-of-fold training predictions.

| Model | Type | Fine-tuning | Learning rate | Max. epochs | Batch (pairs) |
|---|---|---|---|---|---|
| [XLM-R large](https://huggingface.co/joeddav/xlm-roberta-large-xnli) | encoder, pre-trained on NLI | all weights, fp16 | 1e-5 | 5 | 16 |
| [mDeBERTa base](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) | encoder, pre-trained on NLI | all weights, fp32 | 2e-5 | 5 | 16 |

The new heads of the two encoders use ten times the learning rate. All models use AdamW, weight decay 0.01, 10% warm-up, linear decay and gradient clipping at 1.0. The best epoch has the highest mean Weighted F1 of the four tracks on the held-out fold. All settings are in [`src/config.py`](src/config.py).

## Ablation

### Prediction-time ablation

Each row changes one thing. The weights and the offset are chosen again for every variant, on training data only. Scores are means over the four tracks.

<!-- ABLATION -->
| Variant | CV Weighted F1 | dev Weighted F1 | dev SoftCons | dev HardCons | dev NEG recall |
|---|---|---|---|---|---|
| Full system | 0.812 | 0.810 | 0.899 | 0.835 | 0.643 |
| Without XLM-R large | 0.796 | 0.803 | 0.898 | 0.829 | 0.627 |
| Without mDeBERTa base | 0.798 | 0.798 | 0.914 | 0.835 | 0.559 |
| One input order instead of two | 0.806 | 0.805 | 0.852 | 0.800 | 0.661 |
| No NEG offset | 0.811 | 0.810 | 0.909 | 0.843 | 0.610 |
| One fold model instead of five (mean of 5) |  | 0.799 | 0.896 | 0.825 | 0.622 |
<!-- /ABLATION -->

- **Two-order decoding** has the clearest effect on consistency: with one order, SoftCons falls from 0.899 to 0.852 and HardCons from 0.835 to 0.800.
- **Ensembling** two different models, and averaging five fold models, each adds about 0.01 Weighted F1. That is about the size of the seed variation below, so it is a consistent but small gain.
- **The NEG offset does not help on dev.** It was chosen on the training folds, where it raised Weighted F1 by 0.001. On dev, Weighted F1 is the same without it and consistency is slightly higher (HardCons 0.843 instead of 0.835). We keep it because dev is not used for choices, and report this honestly.

### Training ablation

XLM-R large trained with exactly one change (four variants), with the same seed. All rows use the same decoding (both orders, no NEG offset), so differences come from training alone. Changes smaller than about 0.01 are within the seed variation below.

<!-- TRAINING_ABLATION -->
| Variant | CV Weighted F1 | Dev Weighted F1 | Dev SoftCons | Dev HardCons | Dev F1 English | Dev F1 Spanish | Dev F1 Basque | Dev F1 Mixed |
|---|---|---|---|---|---|---|---|---|
| XLM-R large as in the system | 0.800 | 0.798 | 0.914 | 0.835 | 0.837 | 0.812 | 0.787 | 0.757 |
| Without NLI pre-training (plain XLM-R large) | 0.750 | 0.761 | 0.910 | 0.810 | 0.805 | 0.765 | 0.759 | 0.716 |
| Without the reversed copy of each pair | 0.791 | 0.792 | 0.921 | 0.833 | 0.839 | 0.804 | 0.766 | 0.758 |
| Trained on English pairs only | 0.726 | 0.738 | 0.880 | 0.765 | 0.838 | 0.793 | 0.720 | 0.602 |
| NEG loss weight 1.0 instead of 0.5 | 0.799 | 0.801 | 0.915 | 0.835 | 0.835 | 0.819 | 0.783 | 0.765 |
<!-- /TRAINING_ABLATION -->

- **Multilingual training matters most.** The English-only model is as good on English (0.838) but loses 0.019 on Spanish, 0.067 on Basque and 0.155 on Mixed. Basque, the language least like English, and the cross-language pairs need their own training data.
- **NLI pre-training is the second largest gain** (0.037 dev F1), and it helps every track.
- **The reversed training copy adds little.** Dev F1 rises by 0.007, mostly on Spanish and Basque, and consistency is unchanged. The consistency of the system comes from reading both orders at prediction time, not from training.
- **NEG weight 1.0 is as good as 0.5** (0.801 against 0.798, within seed variation). Our reason for 0.5, matching the label mix of the scored items, is not supported by a measurable gain.

![Effect of the NEG offset](results/figures/neg_offset.png)

## Seed variation

The two-encoder ensemble trained with three seeds. Each seed gets its own weights and NEG offset, chosen on its training folds. The final system uses seed 13, which was fixed before training.

<!-- SEEDS -->
| Seed | CV Weighted F1 | Dev Weighted F1 | Dev SoftCons | Dev HardCons | Dev F1 XLM-R large alone | Dev F1 mDeBERTa base alone |
|---|---|---|---|---|---|---|
| 13 | 0.812 | 0.810 | 0.899 | 0.835 | 0.798 | 0.801 |
| 14 | 0.814 | 0.815 | 0.914 | 0.849 | 0.802 | 0.802 |
| 15 | 0.812 | 0.801 | 0.885 | 0.812 | 0.795 | 0.799 |
| mean | 0.813 | 0.809 | 0.899 | 0.832 | 0.798 | 0.801 |
| standard deviation | 0.001 | 0.007 | 0.015 | 0.019 | 0.003 | 0.002 |
<!-- /SEEDS -->

Dev Weighted F1 is 0.809 ± 0.007 over the three seeds, and the cross-validated score varies even less (± 0.001). Consistency varies more (HardCons ± 0.019), so a difference in HardCons below about 0.02 between two systems may be chance.

## Error analysis

Number of wrong dev items by type:

<!-- ERRORS -->
| Error type | English | Spanish | Basque | Mixed |
|---|---|---|---|---|
| true NEG, predicted a relation | 32 | 37 | 37 | 235 |
| true relation, predicted NEG | 54 | 42 | 60 | 404 |
| equivalence confused with entailment | 18 | 36 | 38 | 254 |
| wrong direction (FWD and BWD swapped) | 2 | 2 | 2 | 12 |
<!-- /ERRORS -->

Direction is rarely wrong. Most errors are about whether a pair belongs to NEG. Language pairs with Basque are the hardest.

![Confusion matrices](results/figures/confusion.png)

<img src="results/figures/language_pairs.png" width="380" alt="Weighted F1 by language pair">

Examples that are wrong in all three languages (all of them are in `results/hard_pairs.csv`):

<!-- EXAMPLES -->
| Phrase 1 | Phrase 2 | True label | Predicted |
|---|---|---|---|
| as his security adviser | as national security adviser | BACKWARD_ENTAILMENT | NEGATIVE_OTHER |
| through green grass | in an overgrown green grassy field | BACKWARD_ENTAILMENT | NEGATIVE_OTHER |
| to pay off | of bribing | EQUIVALENCE | NEGATIVE_OTHER |
| at a shoreline | on a beach | EQUIVALENCE | NEGATIVE_OTHER |
| Saudis | Saudi Women | FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT |
| $ 30 billion oil link | $ 25bn oil link | FORWARD_ENTAILMENT | NEGATIVE_OTHER |
| to Cardinals | Vatican | NEGATIVE_OTHER | FORWARD_ENTAILMENT |
| Opens | begins operation | NEGATIVE_OTHER | EQUIVALENCE |
<!-- /EXAMPLES -->

## Reproducibility

### Level 1: results from saved predictions (no GPU)

Requirements: Linux or macOS, `git`, internet access, Python 3.10 to 3.13 with `venv`, about 1 GB of disk space.

```bash
bash reproduce.sh                        # or: PYTHON=python3.11 bash reproduce.sh
```

The same steps by hand, also for Windows (there, use `.venv\Scripts\python`):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.evaluate         # writes results/, submissions/, docs/data/site.json and the tables above
.venv/bin/python -m src.check            # compares results/summary.json with results/expected.json, tolerance 0.001
```

`src.evaluate` clones the official repository at a fixed commit (`2c3e909`), so data and scorer cannot change.

### Level 2: retrain the models (GPU)

The easiest way is Kaggle: open [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb), set your repository address, choose a job (`ablations`, `seeds` or `all`) and run it with GPU T4 ×2. Each job fits in one session. By hand:

Our runs used two Tesla T4 GPUs (16 GB each) on Kaggle. The two encoders took about 1 hour for all five folds; the four training variants take about 2 hours and the two extra seeds about 2 hours.

The complete pipeline, including the variants and seeds, is also in one notebook: [`notebooks/DiCo_NLI.ipynb`](notebooks/DiCo_NLI.ipynb).

```bash
.venv/bin/python -m pip install -r requirements-train.txt
.venv/bin/python -m src.train --from-scratch                          # the final system
.venv/bin/python -m src.train --models xlmr-nonli xlmr-oneway xlmr-english xlmr-negw1     # training ablations
.venv/bin/python -m src.train --models xlmr mdeberta --seeds 14 15             # seed variation
.venv/bin/python -m src.evaluate
.venv/bin/python -m src.check --tolerance 0.02         # compares with the reported numbers
```

- Training uses every visible GPU, one fold per GPU. Limit them with `CUDA_VISIBLE_DEVICES`.
- Logs are in `work/`. If a fold fails, run the same command without `--from-scratch` to train only the missing folds.
- If you complete a model that is not part of the reported results, the ensemble includes it and `src.check` reports that the models differ.
- `--max-hours` stops starting new folds before a time limit. A failed fold is tried once more.
- On Kaggle you can run [`notebooks/DiCo_NLI.ipynb`](notebooks/DiCo_NLI.ipynb) instead, with GPU T4 ×2 and internet on. It contains the whole pipeline and its outputs, including the same ablation table as above. Copy the `.npz` files of `outputs_ml/runs/` to `runs/`.

**Seeds:** folds 0, training 13 (repeat runs 14 and 15), random baseline 2027. They are fixed in `src/config.py`. GPU training is still not bit-identical: we trained the two encoders twice with the same seed, and the mean dev F1 of each model changed by less than 0.01.

### Test-phase submission

Put the official test files (`dico_nli_test_track*.csv`) in `test_data/`. The models must then be run again, because the saved runs contain no test predictions:

```bash
.venv/bin/python -m src.train
TEAM_NAME="omaj-02-24-3403" CONTACT_EMAIL="..." .venv/bin/python -m src.evaluate      # writes submissions/submission_test.zip
```

### After new runs

`src.evaluate` updates the tables in this README, the figures and the project page. Read the sentences around the tables again, then store the new numbers with `python -m src.check --update`.

## Repository

```
reproduce.sh             one command that rebuilds and checks all results
requirements.txt         packages for evaluation (CPU); environment.yml is the conda version
requirements-train.txt   extra packages for training (GPU)
src/
  config.py              paths, seeds, model settings
  data.py                official data, folds, training pairs
  metrics.py             Weighted F1, SoftCons, HardCons, bootstrap
  baselines.py           random, majority, TF-IDF
  train.py               starts training, one fold per GPU
  train_worker.py        trains one model on one fold
  ensemble.py            loads predictions, chooses weights and offset
  evaluate.py            all results, ablation, error analysis, submissions
  figures.py             all figures
  check.py               compares the results with the reported numbers
runs/                    saved predictions of every trained model and fold
results/                 tables, figures, expected.json
submissions/             dev predictions in the official format
notebooks/
  DiCo_NLI.ipynb         the complete pipeline in one notebook, with its outputs
  kaggle_train.ipynb     runs src.train on Kaggle
docs/                    project page (GitHub Pages)
```

## Team and contributions

Team **omaj-02-24-3403**: Malak Alaaeldin, Ola Omara, Jana Wael and Ahmed Temraz (Faculty of Computers and Data Science, Alexandria University). **All four members contributed equally**: each owned one component of the system with its experiments and ablation, and a matching share of the analysis and the paper.

| Member | Code and models | Experiments | Analysis | Writing (paper sections) |
|---|---|---|---|---|
| Malak Alaaeldin | joint multilingual training (language views), two-direction loss | training ablations: English-only, without the reversed copy | error analysis by language pair | Introduction, System Description |
| Ola Omara | two-order decoding, cross-fitted ensemble (encoder weights, NEG offset) | prediction-time ablation | error analysis by error type | Analysis and Discussion, Conclusion |
| Jana Wael | mDeBERTa-v3 fine-tuning, NEG loss weight | training ablation: NEG weight 1.0; seed runs 14 and 15 | seed variation, bootstrap intervals | Results, Limitations |
| Ahmed Temraz | XLM-R large fine-tuning, data pipeline and grouped folds | training ablation: without NLI pre-training; baselines | qualitative examples | Background and Related Work, Experimental Setup |

## Rules and limitations

**Task rules.** We used only the official training data and public pre-trained models. No PhrasIS data, no dev data for training, and no test labels. Each item is predicted from its own two phrases only: we do not use the fact that NEG pairs appear in only one direction in the data files. All external resources are listed below and will be declared in the system description paper and the submission metadata.

**Limitations.**
- Dev has 383 phrase pairs per track. The 95% intervals above are about ±0.035 wide, so small differences between variants are not reliable on their own.
- The ablations change one thing at a time and use one seed. They do not measure how choices interact, and their differences below about 0.01 are within seed variation.
- Spanish and Basque phrases are translations of English ones, so these tracks test translated rather than natively written language.

**Licence.** Our code is under GPL-3.0, the licence of the official task repository, whose development phrases appear in `results/` and on the project page.

## Use of AI assistants

We used Claude (Anthropic) to help write and debug the code, design and analyse experiments, and write this README and the project page. The models were trained by us on Kaggle. Claude was not used to label data or to produce predictions. The team is responsible for all the content. All four members confirmed this statement covers their use of AI tools.

## External resources

No PhrasIS data and no development data were used for training, and no commercial model or API is part of the system.

| Resource | Use | Reference |
|---|---|---|
| [DiCo-NLI data and scorer](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI) | training, dev, evaluation | SemEval-2027 Task 2 organisers |
| [joeddav/xlm-roberta-large-xnli](https://huggingface.co/joeddav/xlm-roberta-large-xnli) | model; fine-tuned by its author on MultiNLI and XNLI | [Conneau et al., 2020](https://arxiv.org/abs/1911.02116); [Conneau et al., 2018](https://arxiv.org/abs/1809.05053) |
| [MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) | model; fine-tuned by its author on multilingual NLI data | [He et al., 2021](https://arxiv.org/abs/2111.09543) |
| [FacebookAI/xlm-roberta-large](https://huggingface.co/FacebookAI/xlm-roberta-large) | model of the training ablation *Without NLI pre-training* | [Conneau et al., 2020](https://arxiv.org/abs/1911.02116) |
| PyTorch, Transformers, scikit-learn, NumPy, pandas, SciPy, Matplotlib | libraries | versions in the requirements files |
| [three.js](https://threejs.org), Familjen Grotesk, Atkinson Hyperlegible Next | project page | licences in `docs/vendor` and `docs/fonts` |

The development phrases in `results/` and on the project page are from the organisers' public data.
