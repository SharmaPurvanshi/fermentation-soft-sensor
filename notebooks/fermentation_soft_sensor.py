# Databricks notebook source
# MAGIC %md
# MAGIC # Predicting penicillin concentration from fermentation sensors
# MAGIC
# MAGIC Penicillin concentration is measured offline in the laboratory, so operators
# MAGIC learn the result hours after the fact. This notebook builds a soft sensor that
# MAGIC estimates it from the online process signals, and then checks whether the same
# MAGIC data can reveal a faulty batch without being told which batches failed.
# MAGIC
# MAGIC Data: IndPenSim (Goldrick et al.), 100 simulated batches of a 100,000 L
# MAGIC penicillin fermentation. Batches 91-100 contain faults.
# MAGIC
# MAGIC Upload `indpensim_process.csv` (see `scripts/prepare_indpensim.py`) and set
# MAGIC `DATA_PATH` below.

# COMMAND ----------

%pip install lightgbm
dbutils.library.restartPython()

# COMMAND ----------

import sys

# Point this at the repo folder and the uploaded CSV.
REPO_PATH = "/Workspace/Repos/<your-user>/fermentation-ml-databricks/src"
DATA_PATH = "/Volumes/<catalog>/<schema>/<volume>/indpensim_process.csv"
sys.path.insert(0, REPO_PATH)

from fermentation_ml import columns as C, data, drift, models

# COMMAND ----------

# MAGIC %md ## 1. Load the batches

# COMMAND ----------

df = data.load(DATA_PATH)
batch_col = C.require(df.columns, C.BATCH)
print(f"{len(df):,} rows across {df[batch_col].nunique()} batches")
display(df.head(5))

# COMMAND ----------

# MAGIC %md ## 2. Features
# MAGIC
# MAGIC Each sensor gets rates of change and rolling statistics, computed inside a
# MAGIC batch so nothing leaks across batch boundaries. Offline laboratory assays are
# MAGIC excluded: a soft sensor given the lab result has nothing left to predict.

# COMMAND ----------

X, y, groups, sensors = data.split_xy(df)
print(f"{len(sensors)} sensors -> {X.shape[1]} features, {len(X):,} rows")

# COMMAND ----------

# MAGIC %md ## 3. Train and track in MLflow
# MAGIC
# MAGIC Readings inside one batch are highly correlated, so cross-validation holds out
# MAGIC whole batches. A random split would report an accuracy the model does not have.

# COMMAND ----------

table = models.run_experiment(
    models.build_models(), X, y, groups,
    experiment="/Users/<your-email>/fermentation-soft-sensor", n_splits=5,
)
display(table)

# COMMAND ----------

# MAGIC %md Each run appears under **Experiments**, with its parameters, per-fold
# MAGIC metrics and the top features. Compare runs there before choosing a model.

# COMMAND ----------

best = table.iloc[0]["model"]
result = models.cross_validate(models.build_models()[best], X, y, groups)
display(result.importances.head(20).rename("importance").reset_index(names="feature"))

# COMMAND ----------

# MAGIC %md ## 4. Finding faulty batches without labels
# MAGIC
# MAGIC Each batch is compared against normal operation with three two-sample tests:
# MAGIC Kolmogorov-Smirnov, maximum mean discrepancy and energy distance. These are the
# MAGIC tests from my master's thesis on drift detection, applied to process data
# MAGIC rather than text.

# COMMAND ----------

scored = drift.score_batches(df, batch_col, sensors, reference_batches=range(1, 91))
display(scored.sort_values("energy", ascending=False).head(15))

# COMMAND ----------

report = drift.evaluate(scored, faulty_batches=data.FAULTY_BATCHES)
display(report)

# COMMAND ----------

# MAGIC %md ## 5. Register the chosen model
# MAGIC
# MAGIC Registering the model is what lets a scientist use the prediction without
# MAGIC touching the machine learning platform behind it.

# COMMAND ----------

import mlflow
from sklearn.base import clone

mlflow.set_experiment("/Users/<your-email>/fermentation-soft-sensor")
with mlflow.start_run(run_name=f"{best}_final"):
    fitted = clone(models.build_models()[best]).fit(models.safe_names(X), y)
    mlflow.sklearn.log_model(fitted, name="model", input_example=models.safe_names(X).head(3))
    mlflow.log_metrics({k: float(v) for k, v in table.iloc[0].items() if k != "model"})
