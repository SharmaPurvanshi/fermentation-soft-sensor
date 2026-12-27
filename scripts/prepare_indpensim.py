"""Shrink the downloaded IndPenSim CSV so it can be uploaded to Databricks.

The published file is about 2.5 GB, almost all of it Raman spectra. Dropping
those columns leaves the process sensors and a file small enough to upload.

    python scripts/prepare_indpensim.py 100_Batches_IndPenSim_V3.csv indpensim_process.csv
"""
from __future__ import annotations

import sys

import pandas as pd

CHUNK = 50_000


def is_raman(name: str) -> bool:
    """Raman columns are named by wavenumber, e.g. "700" or "2400"."""
    return str(name).strip().replace(".", "", 1).isdigit()


def main(src: str, dst: str) -> None:
    header = pd.read_csv(src, nrows=0)
    keep = [c for c in header.columns if not is_raman(c)]
    print(f"Keeping {len(keep)} of {len(header.columns)} columns")

    rows, first = 0, True
    for chunk in pd.read_csv(src, usecols=keep, chunksize=CHUNK):
        chunk.to_csv(dst, index=False, mode="w" if first else "a", header=first)
        first = False
        rows += len(chunk)
        print(f"\r{rows:,} rows", end="", flush=True)
    print(f"\nWrote {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
