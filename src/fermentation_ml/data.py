"""Loading the dataset, and a small simulator used by the tests.

The real data is the IndPenSim benchmark (Goldrick et al.): 100 simulated
batches of a 100,000 L penicillin fermentation, of which batches 91-100
contain faults.  The simulator below is not a substitute for it; it only
produces a small file with the same column names so the pipeline can be tested
without downloading 2.5 GB.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import columns as C

FAULTY_BATCHES = range(91, 101)


def add_batch_id(df: pd.DataFrame) -> pd.DataFrame:
    """Number the batches from the point where the time column restarts.

    The batches are stored one after another, so time climbs through a run and
    then drops back towards zero at the start of the next.  Those drops are the
    batch boundaries, and they survive any mislabelling of the headers.
    """
    time = C.require(df.columns, C.TIME)
    t = pd.to_numeric(df[time], errors="coerce").ffill()
    out = df.copy()
    out[C.DERIVED] = (t.diff().fillna(0) < 0).cumsum() + 1
    return out


def faulty_batches(df: pd.DataFrame) -> list:
    """Batches flagged as faulty by the fault reference column.

    Falls back to the documented batches 91-100 when that column is missing or
    carries nothing, which happens when the shifted headers scramble it.
    """
    batch = C.batch_column(df)
    fault = C.find(df.columns, C.FAULT)
    if fault is not None:
        flagged = pd.to_numeric(df[fault], errors="coerce").fillna(0) != 0
        found = sorted(df.loc[flagged, batch].unique())
        if 0 < len(found) < df[batch].nunique():
            return found
    return [b for b in sorted(df[batch].unique()) if b in set(FAULTY_BATCHES)]


def load(path: str, drop_raman: bool = True) -> pd.DataFrame:
    """Read the dataset and drop the Raman spectra columns.

    The Raman columns are named by wavenumber ("700" ... "2400") and make up
    most of the file.  They are dropped here because this project models the
    standard process sensors.
    """
    df = pd.read_csv(path)
    if drop_raman:
        df = df[[c for c in df.columns if not str(c).strip().replace(".", "", 1).isdigit()]]
    try:
        C.batch_column(df)
    except KeyError:
        df = add_batch_id(df)
    return df


def split_xy(df: pd.DataFrame, row_stride: int = 1):
    """Return features, target, batch labels and the sensor columns used."""
    from .features import build

    batch = C.batch_column(df)
    target = C.require(df.columns, C.TARGET)
    sensors = C.sensor_columns(df.columns)
    X, names = build(df, sensors)
    keep = df[target].notna()
    if row_stride > 1:
        thin = pd.Series(False, index=df.index)
        thin.iloc[::row_stride] = True
        keep &= thin
    return X.loc[keep, names], df.loc[keep, target], df.loc[keep, batch], sensors


def simulate(n_batches: int = 12, faulty_from: int = 10, hours: int = 200,
             step: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """Generate a small fed-batch dataset shaped like IndPenSim.

    Biomass grows on the fed substrate and penicillin accumulates from the
    biomass, which gives the sensors a realistic relationship to the target.
    Faulty batches run with a degraded oxygen transfer and a drifting pH.
    """
    rng = np.random.default_rng(seed)
    steps = int(hours / step)
    rows = []
    for b in range(1, n_batches + 1):
        faulty = b >= faulty_from
        x, s, p, v = 0.1, 15.0, 0.0, 58000.0
        mu_max = 0.09 * (0.6 if faulty else 1.0) * rng.normal(1, 0.03)
        ph, temp = 6.5, 298.0
        for i in range(steps):
            t = i * step
            feed = 0.0 if t < 20 else 80 * (1 + 0.1 * np.sin(t / 25))
            mu = mu_max * s / (0.5 + s)
            dx = mu * x - 0.002 * x
            dp = 0.055 * x * (s / (0.6 + s)) - 0.012 * p
            ds = feed * 0.15 / v * 1000 - (mu / 0.45 + 0.02) * x
            x, s, p = max(x + dx * step, 1e-6), max(s + ds * step, 1e-6), max(p + dp * step, 0.0)
            v += feed * step * 0.01
            ph += (0.0008 if faulty else 0.0) * step + rng.normal(0, 0.004)
            temp += rng.normal(0, 0.02)
            do2 = max(0.4 + 14 * np.exp(-0.35 * x) * (0.5 if faulty else 1.0) + rng.normal(0, 0.05), 0.05)
            rows.append({
                "Time (h)": t,
                "Batch reference(Batch_ref:Batch ref)": b,
                "Penicillin concentration(P:g/L)": p + rng.normal(0, 0.02),
                "Biomass concentration(X:g/L)": x + rng.normal(0, 0.02),
                "Substrate concentration(S:g/L)": s + rng.normal(0, 0.05),
                "Dissolved oxygen concentration(DO2:mg/L)": do2,
                "Sugar feed rate(Fs:L/h)": feed + rng.normal(0, 1.0),
                "Aeration rate(Fg:L/h)": 65 + rng.normal(0, 2),
                "Agitator RPM(RPM:RPM)": 100 + rng.normal(0, 1),
                "Vessel Volume(V:L)": v,
                "pH(pH:pH)": ph,
                "Temperature(T:K)": temp,
                "carbon dioxide percent in off-gas(CO2outgas:%)": 0.5 + 0.08 * x + rng.normal(0, 0.02),
                "Oxygen Uptake Rate(OUR:(g min^{-1}))": 0.4 * x + rng.normal(0, 0.05),
                "Base flow rate(Fb:L/h)": max(rng.normal(8 + 0.4 * x, 1), 0),
                "Fault reference(Fault_ref:Fault ref)": int(faulty),
            })
    return pd.DataFrame(rows)
