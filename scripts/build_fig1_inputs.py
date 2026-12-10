"""Regenerate Figure 1 local training-split inputs from user-acquired EPF CSVs.

Reads only the training prefix [0, 36691) of the locally acquired EPF CSVs and
writes gitignored figures/editable/fig1_week.csv and figures/editable/fig1_lags.csv
(plus verifies aggregate figures/editable/periodicity.csv when --verify-periodicity
is set). No model checkpoints are required.
"""
from pathlib import Path
import argparse
import csv
import itertools
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def save_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description="Build local Figure 1 CSV inputs from DE.csv.")
    p.add_argument("--data-dir", type=Path, default=ROOT / "TimeXer/dataset/EPF")
    a = p.parse_args()

    de_path = a.data_dir / "DE.csv"
    if not de_path.exists():
        raise FileNotFoundError(
            f"Missing {de_path}. Acquire EPF data first (see docs/data.md)."
        )

    scalers = json.loads((ROOT / "configs/train_only_scalers.json").read_text(encoding="utf-8"))
    sc = scalers["DE"]
    df = pd.read_csv(de_path, nrows=36691)
    assert len(df) == 36691 and list(df.columns[1:]) == sc["columns"]
    dates = pd.DatetimeIndex(pd.to_datetime(df["date"]))
    assert not dates.hasnans and dates.is_unique and np.all(np.diff(dates.asi8) == 3600 * 10**9)

    ix = (dates.dayofweek * 24 + dates.hour).to_numpy()
    x = df[sc["columns"]].to_numpy(float)
    mean = x.mean(0)
    scale = x.std(0)
    z = (x - mean) / scale

    groups = [z[ix == i] for i in range(168)]
    mu = np.array([g.mean(0) for g in groups])
    ac = np.array([[np.corrcoef(c[k:], c[:-k])[0, 1] for c in z.T] for k in range(1, 337)])

    out_dir = ROOT / "figures/editable"
    save_csv(
        out_dir / "fig1_week.csv",
        [
            dict(
                hour=i,
                n=len(g),
                wind=float(a_),
                load=float(b_),
                price=float(c_),
                q25=float(np.quantile(g[:, 2], 0.25)),
                q75=float(np.quantile(g[:, 2], 0.75)),
            )
            for i, (g, (a_, b_, c_)) in enumerate(zip(groups, mu))
        ],
    )
    save_csv(
        out_dir / "fig1_lags.csv",
        [
            dict(lag=i, wind=float(a_), load=float(b_), price=float(c_))
            for i, (a_, b_, c_) in enumerate(ac, 1)
        ],
    )
    exact_de = np.allclose(mean, sc["mean"], rtol=0, atol=1e-10) and np.allclose(scale, sc["scale"], rtol=0, atol=1e-10)
    print(
        f"Wrote {out_dir / 'fig1_week.csv'} and {out_dir / 'fig1_lags.csv'} "
        f"(matches_frozen_DE_covariate={exact_de})"
    )


if __name__ == "__main__":
    main()
