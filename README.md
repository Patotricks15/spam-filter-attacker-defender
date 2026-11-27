# Spam filter attacker–defender game

A single attack-then-retrain round between a spam filter (defender) and a spammer (attacker) who edits messages to evade the filter. The defender either keeps its static filter or retrains on the evasions it has seen. The project measures how much retraining helps, and at what attacker budget the defender's best response stops helping.

This is a one-round sequential game. There is no repeated match.

## Problem

Given a trained SMS spam classifier, an attacker who can make up to *k* word-level edits to a spam message wants it classified as ham. The defender can retrain on the evaded messages. Questions:

1. How much does detection drop under attack for a static filter?
2. How much does a filter that retrains on attacked messages recover?
3. For which attacker budget does the defender's best response stop helping?

## Data

SMS Spam Collection (UCI / Kaggle `uciml/sms-spam-collection-dataset`). 5,572 raw rows. After removing exact duplicate messages, 5,158 remain (4,516 ham, 642 spam). See [data/README.md](data/README.md) for the source, the licence status (**unverified**: the Kaggle CLI reports `License(s): unknown`), and download steps.

The data is short, informal English SMS from a specific period and region. It is not representative of current email or messaging spam.

## Method

- **Defender:** TF-IDF (sublinear TF) with class-balanced logistic regression, fit on a stratified 70% train split (seed 42). The 30% test split (193 spam, 1,355 ham) is never used for training or to build the attack pool.
- **Attacker (white-box):** the attacker knows the static filter. It searches over three edit types on a message:
  - delete a word,
  - apply leetspeak substitutions (for example `a→4`, `o→0`), which turns known words into out-of-vocabulary tokens,
  - append one of the 20 vocabulary words with the most negative (ham-indicative) coefficient.
  
  Search is a beam search (width 5) up to 10 edits. It returns the shallowest edit sequence that flips the prediction to ham. This is a heuristic, so it does not guarantee the globally minimal edit set.
- **Protocol (one round):**
  1. Attack the static filter F0 on each test spam message (evaluation set E).
  2. Build the retraining pool: the training set plus the F0 evasions of training spam found at depth ≤ *k_train*.
  3. Retrain F1(*k_train*) on that pool. Evaluate it two ways:
     - **Transfer:** replay the F0 attacks against F1. This is non-adaptive.
     - **Adaptive (best response):** run a fresh attack against F1. This is the attacker's best response to the retrained filter.
  4. Choose *k_train* per budget *k* by maximising the adaptive detection rate on E.
- **Stop criteria:**
  - `stop_budget`: the first attacker budget *k* where the bootstrap CI of the gain (retrain minus static) includes 0. Bootstrap uses 2,000 resamples.
  - `saturation_k_train`: the smallest *k_train* whose detection is within one message (1/193) of the best for that budget.

Notebook: [notebooks/01_analysis.py](notebooks/01_analysis.py) (jupytext percent format). The executed copy is `notebooks/01_analysis.ipynb`.

## Results

Test set: 193 spam, 1,355 ham. Clean (no attack) performance:

| Filter | Accuracy | Spam recall | Ham FPR | ROC-AUC |
|---|---|---|---|---|
| Static F0 | 0.984 | 0.943 | 0.010 | 0.997 |
| Retrained, k_train=1 | 0.983 | 0.943 | 0.012 | 0.996 |
| Retrained, k_train=6 | 0.974 | 0.938 | 0.021 | 0.994 |

Spam detection rate under attack, by attacker budget *k* (adaptive best response, with the gain over the static filter and its 95% bootstrap CI):

| k | Static | Retrained (best response) | Gain | 95% CI | Best k_train | Saturation k_train |
|---|---|---|---|---|---|---|
| 0 | 0.943 | 0.943 | 0.000 | – | 1 | 1 |
| 1 | 0.881 | 0.917 | +0.036 | 0.005 to 0.067 | 6 | 2 |
| 2 | 0.808 | 0.870 | +0.062 | 0.031 to 0.098 | 5 | 4 |
| 3 | 0.684 | 0.824 | +0.140 | 0.093 to 0.192 | 5 | 5 |
| 4 | 0.611 | 0.725 | +0.114 | 0.073 to 0.161 | 6 | 5 |
| 5 | 0.497 | 0.617 | +0.119 | 0.078 to 0.166 | 5 | 5 |
| 6 | 0.399 | 0.534 | +0.135 | 0.088 to 0.187 | 6 | 6 |
| 7 | 0.290 | 0.430 | +0.140 | 0.093 to 0.192 | 6 | 6 |
| 8 | 0.161 | 0.316 | +0.155 | 0.109 to 0.207 | 8 | 8 |
| 9 | 0.073 | 0.176 | +0.104 | 0.062 to 0.150 | 8 | 8 |
| 10 | 0.016 | 0.067 | +0.052 | 0.026 to 0.088 | 6 | 6 |

Key findings:

- **Static filter is fragile.** Detection drops from 0.943 to 0.399 at 6 edits and to 0.016 at 10 edits.
- **Retraining helps at every budget from 1 to 10,** and the gain is significant (CI excludes 0) at every budget from 1 to 10. The gain peaks at about +0.16 near budget 8.
- **Retraining does not reach a stop point within the tested range.** The `stop_budget` criterion never fired (`stop_budget: null`). The gain shrinks at budgets 9 and 10 because the attacker is strong there and little of the spam is still detected in absolute terms. At budget 10, the retrained filter detects only 6.7% of spam. The "stop helping" question therefore has a weaker answer in this setting: the defender's relative benefit falls off above about 8 edits, while the absolute detection stays low.
- **Transfer overstates robustness.** Replaying the static attacks against the retrained filter gives much higher detection than a fresh attack on it. The adaptive numbers above are the relevant ones.
- **Retraining has a cost.** Ham false-positive rate rises from 0.010 (static) to 0.021 at k_train=6. The retrained filter with the largest k_train also has lower clean accuracy.

Figures (in `reports/figures/`):

![Detection vs attacker budget](reports/figures/detection_vs_budget.png)

![Best-response gain by budget](reports/figures/best_response_gain.png)

![Retraining budget heatmap](reports/figures/retraining_budget_heatmap.png)

![Evasion depth histogram](reports/figures/evasion_depth_hist.png)

Raw numbers: `reports/*.csv` and `reports/summary.json`.

## Limitations

- **White-box, one-shot attacker.** The attacker knows the static filter's coefficients. The adaptive results assume the attacker re-attacks the retrained filter in full, not a stronger adversary who adapts over many rounds. This is intentionally a single round, not a repeated game.
- **Heuristic minimal edits.** Beam search (width 5) finds shallow evasions but does not guarantee the minimum number of edits. Real minimal evasions may be smaller, so detection under attack may be overstated, and the gains may be understated or overstated.
- **Optimistic best response.** The defender picks *k_train* using the same test-set detection it is then reported on. The reported best-response gains are therefore optimistic. The saturation column is less affected because it is a tolerance rule, but it is also chosen on the test set.
- **Small test set.** 193 spam messages give wide intervals (roughly ±3 to ±7 percentage points on detection). Results come from one stratified split (seed 42). No repeated splits were run.
- **Data fit.** SMS messages from a specific corpus, with a lot of short text. Modern spam in email or messaging apps will differ in length, language, and obfuscation style.
- **Dedupe.** Exact duplicate messages were removed (5,572 → 5,158). This changes class balance slightly and may remove legitimate repeats.
- **Licence unverified.** The Kaggle CLI did not report a licence for the dataset. Use only for research and portfolio purposes until the licence is confirmed.

## How to run

Requires Python 3.12 and the Kaggle CLI configured in `~/.kaggle`. Never commit tokens.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Download the dataset (raw data is git-ignored)
env -u KAGGLE_API_TOKEN /home/patotricks15/.local/share/kaggle-venv/bin/kaggle datasets download -d uciml/sms-spam-collection-dataset -p data/raw --unzip

# Tests (offline)
.venv/bin/pytest -q

# Notebook: convert and execute in place (regenerates reports/ and figures)
cd notebooks
../.venv/bin/jupytext --to ipynb 01_analysis.py -o 01_analysis.ipynb
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 01_analysis.ipynb
cd ..

# API
.venv/bin/uvicorn spam_filter_game.api:create_app --factory --port 8000
curl -s localhost:8000/health
curl -s -X POST localhost:8000/classify -H 'content-type: application/json' \
  -d '{"message":"WINNER!! You have won a free prize. Call now"}'
```

The `/classify` endpoint returns `{"label": "spam" | "ham", "spam_probability": float}`. Blank or missing `message` fields, and invalid JSON, return HTTP 422.
