# Predicting penicillin concentration from fermentation sensors

Penicillin concentration is measured offline in a laboratory, so operators learn the
result hours after the fact. This project builds a **soft sensor** that estimates it
from the online process signals, tracks every experiment in MLflow, and then checks
whether the same data can reveal a **faulty batch without being told which batches
failed**.

Data: [IndPenSim](https://data.mendeley.com/datasets/pdnjz7zz5x/2) (Goldrick et al.,
CC BY 4.0) — 100 simulated batches of a 100,000 L penicillin fermentation. Batches
91–100 contain faults.

## Results

<!-- Replace this section with your own numbers once the notebook has run on the real data. -->
_To be filled in after running `notebooks/fermentation_soft_sensor.py` on IndPenSim._

| Model | RMSE (g/L) | MAE | R² |
|---|---|---|---|
| Ridge (baseline) | | | |
| Random Forest | | | |
| LightGBM | | | |

| Fault detection | AUROC | Average precision |
|---|---|---|
| Kolmogorov–Smirnov | | |
| Maximum mean discrepancy | | |
| Energy distance | | |

## How it works

**Validation by batch.** Readings within one fermentation are highly correlated, so a
random train/test split puts neighbouring readings on both sides and reports an
accuracy the model does not have. Every split here holds out whole batches
(`GroupKFold` on the batch reference).

**No leakage from the laboratory.** Offline assays (penicillin, biomass, ammonia and
viscosity measured in the lab) are excluded from the features. A soft sensor handed
the lab result has nothing left to predict.

**Features.** Each online sensor contributes its raw value, differences over 1, 3 and
6 hours, rolling mean and standard deviation over 6 and 24 hours, and a cumulative
total. All are computed inside a batch, so no information crosses a batch boundary.

**A baseline worth beating.** Ridge regression is trained alongside the tree models.
A gradient boosting model that cannot beat a linear baseline is not worth its extra
complexity.

**Fault detection without labels.** Each batch is compared against normal operation
using three unsupervised two-sample tests — Kolmogorov–Smirnov, maximum mean
discrepancy (RBF kernel, median heuristic) and energy distance. These are the tests
from my master's thesis on drift detection in data streams, applied here to
multivariate process data instead of text embeddings. Features are standardised on
the reference batches alone, so test batches are judged against what normal
operation looked like.

## Running it

**1. Get the data.** Download `100_Batches_IndPenSim_V3.csv` from
[Mendeley](https://data.mendeley.com/datasets/pdnjz7zz5x/2) (about 2.5 GB, mostly
Raman spectra), then shrink it to the process sensors:

```bash
python scripts/prepare_indpensim.py 100_Batches_IndPenSim_V3.csv indpensim_process.csv
```

**2. In Databricks.** Clone this repo into your workspace, upload
`indpensim_process.csv` to a volume, then open
`notebooks/fermentation_soft_sensor.py` and set `REPO_PATH`, `DATA_PATH` and the
experiment path at the top.

**3. Locally**, without Databricks:

```bash
pip install -r requirements.txt
python scripts/demo_on_simulated_data.py   # runs on simulated data
pytest tests -q
```

## Tests

`tests/test_pipeline.py` runs the whole pipeline on a small simulated fed-batch
dataset that carries the same column names as IndPenSim, so the code is proven before
it meets the full file. The tests check that features never cross a batch boundary,
that the target never leaks into the features, that the models beat the mean, and
that the drift tests separate faulty batches from normal ones.

The simulator exists only to exercise the code. Its figures are not results, and its
near-linear dynamics favour the linear baseline in a way the real data will not.

## Layout

```
src/fermentation_ml/
    columns.py    resolve IndPenSim's long column names by substring
    data.py       loading, train/test split, fed-batch simulator for tests
    features.py   per-batch differences, rolling statistics, cumulative totals
    models.py     Ridge / Random Forest / LightGBM, grouped CV, MLflow logging
    drift.py      KS, MMD and energy-distance tests for batch-level faults
notebooks/        Databricks notebook
scripts/          data preparation and a local demo
tests/            end-to-end tests on simulated data
```

## Reference

Goldrick, S., Duran-Villalobos, C. A., Jankauskas, K., Lovett, D., Farid, S. S., &
Lennox, B. (2019). Modern day monitoring and control challenges outlined on an
industrial-scale benchmark fermentation process. *Computers and Chemical
Engineering*, 130, 106471.
