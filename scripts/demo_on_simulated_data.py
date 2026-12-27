"""Run the whole pipeline on simulated data, as a smoke test before Databricks.

    python scripts/demo_on_simulated_data.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from fermentation_ml import columns as C, data, drift, models

df = data.simulate(n_batches=20, faulty_from=18, hours=200)
print(f"{len(df):,} rows, {df[C.require(df.columns, C.BATCH)].nunique()} batches")

X, y, groups, sensors = data.split_xy(df)
print(f"{len(sensors)} sensors -> {X.shape[1]} features")

table = models.run_experiment(models.build_models(), X, y, groups, n_splits=5)
print("\nSoft sensor, grouped by batch:\n", table.to_string(index=False))

scored = drift.score_batches(df, C.require(df.columns, C.BATCH), sensors, reference_batches=range(1, 15))
print("\nFault detection:\n", drift.evaluate(scored, faulty_batches=range(18, 21)).to_string(index=False))
