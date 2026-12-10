"""Verify EPF benchmark CSVs for schema, chronology, scalers, and checksums.

Supports two verification modes:
  --mode exact   Checks exact historical frozen benchmark CSV SHA-256 hashes,
                 train-only scalers, and bounded numeric prefix SHA-256 hashes.
  --mode zenodo  Checks CSVs prepared via scripts/prepare_epf_data.py from
                 official Zenodo record 4624805 (exact match on NP/BE/FR,
                 machine-precision scaler parity on PJM, and exact OT + load
                 parity on DE with explicit notice of the PV+Wind vs Wind
                 covariate difference).
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description="Verify local EPF market CSVs.")
    p.add_argument("--mode", choices=["exact", "zenodo"], default="exact")
    p.add_argument("--data-dir", type=Path, default=ROOT / "TimeXer/dataset/EPF")
    a = p.parse_args()

    scalers = json.loads((ROOT / "configs/train_only_scalers.json").read_text(encoding="utf-8"))
    for row in json.loads((ROOT / "configs/datasets.json").read_text(encoding="utf-8")):
        m = row["market"]
        path = a.data_dir / f"{m}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. See docs/data.md and scripts/prepare_epf_data.py."
            )
        if a.mode == "exact":
            got = hashlib.sha256(path.read_bytes()).hexdigest()
            if got != row["frozen_benchmark_sha256"]:
                raise ValueError(
                    f"Exact benchmark SHA-256 mismatch for {path}: got {got}, "
                    f"expected {row['frozen_benchmark_sha256']}. "
                    "If using Zenodo 4624805 preprocessed files, pass --mode zenodo."
                )

        frame = pd.read_csv(path)
        dates = pd.DatetimeIndex(pd.to_datetime(frame.date))
        assert len(frame) == 52416 and not dates.hasnans
        assert dates.is_unique and np.all(np.diff(dates.asi8) == 3600 * 10**9)
        sc = scalers[m]
        assert list(frame.columns[1:]) == sc["columns"] and sc["columns"][-1] == "OT"
        arr = frame[sc["columns"]].to_numpy(float)
        assert np.isfinite(arr).all()

        if a.mode == "exact" or m in ("NP", "BE", "FR"):
            assert np.allclose(arr[:36691].mean(0), sc["mean"], rtol=0, atol=1e-10)
            assert np.allclose(arr[:36691].std(0), sc["scale"], rtol=0, atol=1e-10)
            assert hashlib.sha256(arr[:41933].tobytes()).hexdigest() == sc["bounded_numeric_sha256"]
            print(f"{m} PASS ({a.mode}): schema, chronology, scaler, bounded hash")
        elif m == "PJM":
            assert np.allclose(arr[:36691].mean(0), sc["mean"], rtol=0, atol=1e-10)
            assert np.allclose(arr[:36691].std(0), sc["scale"], rtol=0, atol=1e-10)
            print(f"{m} PASS (zenodo): schema, chronology, scaler (float-format parity)")
        elif m == "DE":
            # Target OT (col 2) and Ampirion load forecast (col 1) match exactly;
            # Zenodo col 0 is PV+Wind Forecast instead of frozen benchmark Wind power forecast.
            assert np.allclose(arr[:36691, 1:].mean(0), sc["mean"][1:], rtol=0, atol=1e-10)
            assert np.allclose(arr[:36691, 1:].std(0), sc["scale"][1:], rtol=0, atol=1e-10)
            print(
                f"{m} PASS (zenodo, with documented caveat): schema, chronology, OT & load scalers match; "
                "col 0 is Zenodo PV+Wind Forecast (differs from frozen Wind power forecast)"
            )


if __name__ == "__main__":
    main()
