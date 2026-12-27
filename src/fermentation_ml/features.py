"""Features for predicting penicillin concentration from online sensors.

Fermentation is a batch process: a reading means little on its own, but a lot
relative to where the batch is and how fast things are changing.  The features
below therefore add batch time, rolling means and rates of change, all computed
inside a batch so that no information crosses a batch boundary.
"""
from __future__ import annotations

import pandas as pd

from . import columns as C

LAGS = (1, 3, 6)
ROLLING = (6, 24)


def build(df: pd.DataFrame, sensors: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Return the frame with engineered features, and the feature names.

    Rows keep their original order and index, so the frame can be joined back
    to the target and the batch reference.
    """
    batch = C.require(df.columns, C.BATCH)
    time = C.require(df.columns, C.TIME)
    sensors = sensors or C.sensor_columns(df.columns)
    if not sensors:
        raise ValueError("No online sensor columns found.")

    df = df.sort_values([batch, time])
    g = df.groupby(batch, sort=False)
    parts, names = [df[[time]].copy()], [time]

    # Elapsed fraction of the batch: late readings behave differently to early ones.
    frac = g[time].transform(lambda s: (s - s.min()) / max(s.max() - s.min(), 1e-9))
    parts.append(frac.rename("batch_progress"))
    names.append("batch_progress")

    for col in sensors:
        s = df[col]
        parts.append(s)
        names.append(col)
        for lag in LAGS:
            n = f"{col}__diff{lag}"
            parts.append(g[col].diff(lag).rename(n))
            names.append(n)
        for win in ROLLING:
            roll = g[col].rolling(win, min_periods=1)
            for stat in ("mean", "std"):
                n = f"{col}__{stat}{win}"
                parts.append(getattr(roll, stat)().reset_index(level=0, drop=True).rename(n))
                names.append(n)
        # Cumulative total matters for anything fed into the vessel.
        n = f"{col}__cumsum"
        parts.append(g[col].cumsum().rename(n))
        names.append(n)

    out = pd.concat(parts, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    return out.fillna(0.0), [n for i, n in enumerate(names) if n not in names[:i]]
