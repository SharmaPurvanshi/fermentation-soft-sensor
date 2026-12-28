"""Column lookup for the IndPenSim dataset.

The published CSV has long column names such as
``Penicillin concentration(P:g/L)``.  Matching those strings exactly is
fragile, because the names differ slightly between dataset versions, so every
column is resolved here by a short, case-insensitive substring instead.
"""
from __future__ import annotations

BATCH = "batch reference"
PAT = "pat_ref"
DERIVED = "batch_id"
TIME = "time (h)"
TARGET = "penicillin concentration(p:"
FAULT = "fault reference"

# Online sensors and actuators only: measurements a plant records continuously.
# Offline laboratory assays are excluded, because a soft sensor that is given
# the lab result has nothing left to predict.
SENSOR_KEYS = [
    "aeration rate", "agitator rpm", "sugar feed rate", "acid flow rate",
    "base flow rate", "heating/cooling water flow rate", "heating water flow rate",
    "water for injection", "air head pressure", "dumped broth flow",
    "substrate concentration", "dissolved oxygen concentration",
    "vessel volume", "vessel weight", "ph(ph:ph)", "temperature(t:",
    "generated heat", "carbon dioxide percent in off-gas", "paa flow",
    "oil flow", "oxygen uptake rate", "oxygen in percent in off-gas",
    "carbon evolution rate", "ammonia shots",
]


def find(columns, key: str) -> str | None:
    """Return the first column whose name contains ``key``, ignoring case."""
    key = key.lower()
    for c in columns:
        if key in str(c).lower():
            return c
    return None


def require(columns, key: str) -> str:
    col = find(columns, key)
    if col is None:
        raise KeyError(f"No column matching {key!r}. Columns seen: {list(columns)[:12]}")
    return col


def batch_column(df) -> str:
    """Return the column that really holds the batch number.

    Labels cannot be trusted in this file.  The header "Batch reference" sits
    above the PAT control flag, and one header contains commas, so a CSV reader
    splits it into extra columns and shifts the batch numbers somewhere else
    entirely.  A column therefore qualifies only if it actually looks like a
    batch id, meaning it has many distinct values.  When none does,
    ``data.add_batch_id`` derives one from the time column instead.
    """
    if DERIVED in df.columns:
        return DERIVED
    expected = count_runs(df)
    for name in (find(df.columns, BATCH), find(df.columns, PAT)):
        if name is not None and df[name].nunique() == expected:
            return name
    raise KeyError(
        f"No column holds {expected} batch ids. Call data.add_batch_id(df) first."
    )


def count_runs(df) -> int:
    """How many batches the file holds, counted from the time column.

    Batches are stored one after another, so time climbs through a run and then
    drops back towards zero at the start of the next.  Counting those drops is
    independent of every header in the file.
    """
    import pandas as pd

    t = pd.to_numeric(df[require(df.columns, TIME)], errors="coerce").ffill()
    return int((t.diff() < 0).sum()) + 1


def sensor_columns(columns) -> list[str]:
    """Online sensor columns present in this file, in a stable order."""
    out, seen = [], set()
    for key in SENSOR_KEYS:
        col = find(columns, key)
        if col is not None and col not in seen:
            seen.add(col)
            out.append(col)
    return out
