"""End-to-end tests on simulated data, so the pipeline is proven before it
meets the 2.5 GB real dataset."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from fermentation_ml import columns as C, data, drift, models


def test_columns_resolve():
    df = data.simulate(n_batches=2, hours=20)
    assert C.require(df.columns, C.BATCH).startswith("Batch reference")
    assert "Penicillin" in C.require(df.columns, C.TARGET)
    sensors = C.sensor_columns(df.columns)
    assert len(sensors) >= 8
    # The target and offline assays must never be fed back in as features.
    assert not any("Penicillin" in s for s in sensors)


def test_features_do_not_cross_batches():
    df = data.simulate(n_batches=3, hours=30)
    X, y, g, _ = data.split_xy(df)
    assert len(X) == len(y) == len(g)
    assert np.isfinite(X.to_numpy()).all()
    diff = [c for c in X.columns if c.endswith("__diff1")][0]
    first_rows = df.groupby(C.require(df.columns, C.BATCH)).head(1).index
    assert (X.loc[first_rows, diff] == 0).all(), "first row of a batch has no previous row"


def test_models_beat_the_mean():
    df = data.simulate(n_batches=8, hours=120)
    X, y, g, _ = data.split_xy(df)
    table = models.run_experiment(models.build_models(), X, y, g, n_splits=4)
    assert set(table["model"]) == {"ridge", "random_forest", "lightgbm"}
    baseline = float(np.sqrt(((y - y.mean()) ** 2).mean()))
    assert table["rmse"].min() < 0.5 * baseline
    assert table["r2"].max() > 0.8


def test_drift_finds_faulty_batches():
    df = data.simulate(n_batches=12, faulty_from=10, hours=150)
    batch = C.require(df.columns, C.BATCH)
    sensors = C.sensor_columns(df.columns)
    scored = drift.score_batches(df, batch, sensors, reference_batches=range(1, 9))
    assert len(scored) == 12
    report = drift.evaluate(scored, faulty_batches=range(10, 13))
    assert report["auroc"].max() > 0.9, report


def test_load_drops_raman_columns(tmp_path="/tmp"):
    df = data.simulate(n_batches=1, hours=10)
    df["700"], df["2400"] = 1.0, 2.0
    path = f"{tmp_path}/raman.csv"
    df.to_csv(path, index=False)
    loaded = data.load(path)
    assert "700" not in loaded.columns and "2400" not in loaded.columns
    assert C.require(loaded.columns, C.TARGET) in loaded.columns


def test_special_characters_in_column_names_are_handled():
    """IndPenSim names such as 'Oxygen Uptake Rate(OUR:(g min^{-1}))' contain
    characters LightGBM refuses, so they must be sanitised before fitting."""
    df = data.simulate(n_batches=6, hours=90)
    X, y, g, _ = data.split_xy(df)
    assert any(ch in c for c in X.columns for ch in "({:^}")
    safe = models.safe_names(X)
    assert all(c.replace("_", "").isalnum() for c in safe.columns)
    assert len(set(safe.columns)) == len(safe.columns)
    result = models.cross_validate(models.build_models()["lightgbm"], X, y, g, n_splits=3)
    assert result.importances.index[0] in X.columns
