# MLB Free-Agent Contract Predictor

Can a neural network predict the **length** and **average annual value (AAV)** of an MLB contract
from a player's performance history? This project builds a cleaned dataset of 1,904 post-rookie
MLB contracts (free agents and extensions, offseasons 2014-2025), then compares a two-output
neural network against linear and boosted-tree baselines under a strict time-based split. A recurrent
(GRU) model that reads each player's seasons in order is included as an extension.

Final project for *Artificial Neural Networks and Deep Learning* by Kyle Vogel, Alex Elias and Liam Scanlon.

## Status

| Stage | State |
| --- | --- |
| Contract data collected, cleaned, validated | Done |
| Performance features from Baseball-Reference (3-season averages of WAR plus OPS+/BA/R for hitters, ERA+/FIP/WHIP for pitchers, and award flags) | Done: 862 hitter and 1,031 pitcher rows (11 contracts with no MLB season in the window are dropped and logged) |
| Train / validation / test split and evaluation metrics | Done (`src/splits.py`, `src/metrics.py`) |
| Linear baseline (ridge) | Built and updated to D-19 (`src/linear_model.py`; the original D-18 version is kept for comparison) |
| Boosted-tree baseline | Built and updated to D-19 (`src/boosted_tree.py`) |
| Two-output neural network | Built, updated to D-19 and tuned on validation (`src/train_nn.py`, `src/tune_nn.py`) |
| GRU over season-by-season history (D-23) | Built and tuned on validation (`src/train_rnn.py`, `src/tune_rnn.py`) |
| Naive baseline and bootstrap ranges on validation | Done for all four models |
| `--final` mode and test predictions | Done for all four models (`results/test_predictions_*.csv`) |
| Test-set scoring (2024-2025, once, `src/final_test.py`) | Done, once (`results/test_metrics.csv`) |

## The dataset

**Dataset:** [`data/processed/contracts.csv`](data/processed/contracts.csv), with the model inputs in
[hitters](data/processed/contracts_features_hitters.csv) and [pitchers](data/processed/contracts_features_pitchers.csv).

One row per guaranteed major-league contract signed after a player's
rookie deal.

| | |
| --- | --- |
| Rows | 1,904 (863 hitters, 1,041 pitchers) |
| Contract types | 1,586 free agent, 146 arbitration-years extension, 111 veteran extension, 61 pre-arbitration extension |
| Window | Offseasons 2014 to 2025 (a class runs Nov 1 to Oct 31 of the following year) |
| Targets | `years_new` (new years from the signing date) and `aav_nominal` ($M) |
| Also stored | `aav_adjusted` (deferrals discounted), previous-contract features, contract flags |
| Split | Train 2014-2021 (1,192), validation 2022-2023 (346), test 2024-2025 (366, used once) |

## Test results (2024-2025)

**The GRU, which reads season-by-season stats in order, had the lowest salary error for both hitters and pitchers.**
Every model beat the naive guess on MAE and R² in all bootstrap resamples. The test set was scored once, after every
model and setting was fixed (D-22, D-24): 146 hitter and 214 pitcher contracts. Bold marks the best model.

| Model | Group | MAE ($M) | R² (log AAV) | Length balanced accuracy | Length accuracy | Length error (years) |
| --- | --- | --- | --- | --- | --- | --- |
| Linear | Hitters | 3.94 | 0.660 | 0.453 | 0.685 | 0.73 |
| Boosted trees | Hitters | 3.56 | 0.704 | 0.445 | 0.705 | 0.72 |
| Neural network | Hitters | 3.43 | 0.694 | 0.493 | 0.719 | 0.68 |
| GRU | Hitters | **3.04** | **0.708** | **0.568** | **0.774** | **0.57** |
| Naive guess (no stats) | Hitters | 6.56 | 0.058 | 0.253 | 0.685 | 0.88 |
| Linear | Pitchers | 4.25 | 0.465 | 0.382 | 0.570 | 0.73 |
| Boosted trees | Pitchers | 3.91 | 0.455 | 0.429 | 0.612 | 0.61 |
| Neural network | Pitchers | 4.03 | 0.468 | 0.438 | **0.701** | 0.53 |
| GRU | Pitchers | **3.20** | **0.577** | **0.472** | 0.668 | **0.51** |
| Naive guess (no stats) | Pitchers | 5.00 | 0.186 | 0.322 | 0.762 | 0.48 |

How to read this:

- **Salary:** the GRU's clearest lead is on pitchers (R² 0.58 against at most 0.47 for the others). For hitters its R²
  is about level with boosted trees (0.708 and 0.704).
- **Uncertainty:** most of the models' 95% ranges overlap (see the figures), and the scoring did not test models against
  each other, so treat the order of the models with caution.
- **Contract length is harder:** for pitchers, the naive guess beats every model on plain accuracy and on error in years.
  The models do better than it on balanced accuracy.

![Test salary metrics with 95% ranges for four models and a naive guess](figures/test_aav.png)
![Test contract-length metrics with 95% ranges](figures/test_length.png)

## Validation results (2022-2023)

**Summary:** all four models predict salary far better than a naive guess based only on contract type and position.
Their 95% ranges overlap heavily, so validation does not show which model is best. MAE and R² are the main metrics.

The first three models use the same inputs (D-18). The GRU replaces the 3-season averages with the last 5
seasons in order and keeps the other inputs (D-23). All four share the same split and metrics. AAV is fit as a share of
that season's luxury-tax threshold, so salary growth over time doesn't bias the model, and scored on
nominal AAV in $M (D-19). Contract length is predicted as one of five classes: 1, 2, 3, 4-5 or 6+ years.
Balanced accuracy weights each class equally, so a model cannot score well by always guessing 1 year.

| Model (version) | Group | R² (log AAV) | MAE ($M) | Length accuracy | Length balanced accuracy |
| --- | --- | --- | --- | --- | --- |
| Linear (v2, D-19) | Hitters | 0.526 | 3.72 | 0.591 | 0.429 |
| Boosted trees (v4, D-19) | Hitters | 0.574 | 3.27 | 0.610 | 0.443 |
| Neural network (v4, tuned, 5 seeds) | Hitters | 0.565 | 3.36 | 0.620 | 0.405 |
| GRU (D-23, 5 seeds) | Hitters | **0.649** | **2.93** | **0.678** | **0.451** |
| Linear (v2, D-19) | Pitchers | 0.494 | 3.71 | 0.557 | **0.444** |
| Boosted trees (v4, D-19) | Pitchers | 0.498 | 3.57 | 0.562 | 0.377 |
| Neural network (v4, tuned, 5 seeds) | Pitchers | 0.545 | 3.55 | 0.579 | 0.365 |
| GRU (D-23, 5 seeds) | Pitchers | **0.593** | **3.33** | **0.614** | 0.408 |
| Naive guess (no stats) | Hitters | 0.050 | 5.61 | 0.610 | 0.231 |
| Naive guess (no stats) | Pitchers | 0.185 | 4.88 | 0.616 | 0.291 |

These are validation numbers, used to make choices, so they are optimistic. The test results are above. Every earlier version of every model is kept in
[`results/model_history.csv`](results/model_history.csv), so the improvement from one version to the
next can be traced (for example, pitcher R² for the network went from 0.428 to 0.545 over four versions).

Every rule (what counts as a contract, what is excluded and why) is in [`DATA_SPEC.md`](DATA_SPEC.md).
Every judgment call, who made it and the evidence is in [`DECISIONS.md`](DECISIONS.md), including the
mistakes the AI assistant made and how we caught them. Every dropped row is logged with a reason in
`data/processed/prepare_dropped.csv`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt   # Python 3.13; reproduces the committed results exactly
python -m pytest -q tests          # data validation and unit tests
python src/linear_model.py         # ridge baseline       -> results/linear_val_metrics.csv
python src/boosted_tree.py         # boosted trees        -> results/boosted_tree_val_metrics.csv
python src/train_nn.py --group hitters --tuned    # network, 5 seeds -> results/nn_val_metrics.csv
python src/train_nn.py --group pitchers --tuned
python src/boosted_tree_uncertainty.py   # naive baseline and 95% ranges (also linear_uncertainty.py, nn_uncertainty.py)
python src/train_rnn.py --group hitters  # GRU sanity run, 5 seeds (default settings; prints validation metrics)
python src/tune_rnn.py             # GRU tuning -> results/rnn_val_metrics.csv, rnn_val_uncertainty.csv (about 15-40 min)
python figures/make_figures.py     # -> figures/*.png
sha256sum -c results/test_checksums.sha256   # the committed test predictions and metrics are unchanged
```

With only the minimum versions in `requirements.txt`, boosted-tree results can differ slightly (seen with newer numpy and pandas).

**Test run (D-22, D-24), done once, do not repeat:** each model's `--final` mode trained on 2014-2023 and wrote
`results/test_predictions_<model>.csv`; `src/final_test.py` then scored them into `results/test_metrics.csv`.
It refuses to run while that file exists. `results/test_checksums.sha256` records the SHA-256 of the five test
files, as reported in #84, #86, #110 and #112, so `sha256sum -c` shows they have not changed since.

`python src/tune_nn.py` reruns the network's validation grid search (about 12 minutes on 2 cores).

To rebuild the performance features:

```bash
python src/scrape_bref_stats.py    # downloads Baseball-Reference season tables to data/raw/ (needs internet)
python src/build_features.py       # writes data/processed/contracts_features_hitters.csv and _pitchers.csv
python src/build_sequences.py      # GRU inputs: data/processed/sequences_hitters.csv and _pitchers.csv
```

The Baseball-Reference season tables are not committed, so the feature files cannot be rebuilt without the scrape step.
The earlier FanGraphs approach (`src/fetch_stats.py`, replaced by the Baseball-Reference features in D-15) was removed in #41 and is still in the git history.
To rebuild the contract dataset from the raw Spotrac scrape, see the pipeline order in [`AGENTS.md`](AGENTS.md).

## Figures

All made by [`figures/make_figures.py`](figures/make_figures.py) (`python figures/make_figures.py`) from the committed
data and results files.

| Figure | Made by |
| --- | --- |
| Contracts per offseason | `data_split()` |
| Salary prediction on validation | `comparison()`, called in `main()` |
| Contract length on validation | `comparison()`, called in `main()` |
| Salary prediction on the test set (shown under Test results) | `comparison()` with `test_ranges()`, called in `main()` |
| Contract length on the test set (shown under Test results) | `comparison()` with `test_ranges()`, called in `main()` |

![Contracts per offseason, split into train, validation and test](figures/data_split.png)
![Validation salary metrics with 95% ranges for four models and a naive guess](figures/validation_aav.png)
![Validation contract-length metrics with 95% ranges](figures/validation_length.png)

## Repo layout

```
src/        pipeline (scrape, clean, features), splits, metrics, salary scale, the four models and final_test.py
tests/      pytest tests, including regression tests for data-quality fixes
data/raw/   hand-kept, source-cited correction files (raw Spotrac scrapes are git-ignored)
data/processed/   cleaned dataset, drop/review logs, feature datasets (hitters, pitchers)
results/          validation metrics and ranges, tuning tables, model_history.csv, test predictions and metrics
figures/          figures for the README and presentation (with the code that makes them)
```

## How we work

Issue-driven development with enforced review: every change starts as a GitHub issue (feature,
experiment or chore template), lands through one small pull request that links it, and needs a
teammate's approval before merging. Templates are in `.github/`; agent rules are in [`AGENTS.md`](AGENTS.md).

## Future work

- Pretraining the network to predict next-season WAR (in our proposal, not implemented).
- Using the reliever-role columns (saves, games finished, starts share) and recency-weighted stats.

## AI use

Planning, parts of the data pipeline and parts of the model code were done with Claude (Anthropic). AI-assisted commits carry a
`Co-Authored-By` line and each PR states how AI was used. AI mistakes and fixes are logged in `DECISIONS.md`.

## Data sources and credits

Contract terms were collected from [Spotrac](https://www.spotrac.com), checked against MLB.com, MLB Trade
Rumors, Baseball-Reference, FanGraphs and news reports, and joined to player IDs from the
[Chadwick Bureau register](https://github.com/chadwickbureau/register). Performance statistics and awards come from
[Baseball-Reference](https://www.baseball-reference.com) season tables. The raw Spotrac pages are not in this
repo (personal-use terms); the cleaned dataset is published with the permission of our course instructor.
If a data owner objects, we will remove the file.
