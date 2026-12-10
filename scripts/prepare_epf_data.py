"""Preprocess official Zenodo EPF benchmark CSVs (10.5281/zenodo.4624805) for ExoCycle.

Converts raw CSVs downloaded from Zenodo record 4624805 (Lago et al., Applied Energy
2021; epftoolbox benchmark) into the column order expected by Time-Series-Library's
Dataset_Custom: [date, exog_1, exog_2, OT].

No raw market data are bundled with this repository. Users must acquire the official
CSV files directly under Zenodo and underlying market-provider terms, or supply
--download to fetch them directly from Zenodo record 4624805.
"""
from pathlib import Path
import argparse
import hashlib
import json
import urllib.request
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Column mappings from Zenodo 4624805 CSV headers to Dataset_Custom layout:
# (date_col, exog1_col, exog2_col, price_col) -> output names matching configs/train_only_scalers.json
ZENODO_MAP = {
    "NP": ("Date", " Grid load forecast", " Wind power forecast", " Price"),
    "PJM": ("Date", " System load forecast", " Zonal COMED load foecast", " Zonal COMED price"),
    "BE": ("Date", " Generation forecast", " System load forecast", " Prices"),
    "FR": ("Date", " Generation forecast", " System load forecast", " Prices"),
    "DE": ("Unnamed: 0", "PV+Wind Forecast", "Ampirion Load Forecast", "Price"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description="Preprocess official Zenodo 4624805 EPF CSVs.")
    p.add_argument(
        "--source-dir",
        type=Path,
        default=ROOT / "work/raw_zenodo_epf",
        help="Directory holding downloaded Zenodo {NP,PJM,BE,FR,DE}.csv files.",
    )
    p.add_argument(
        "--dest-dir",
        type=Path,
        default=ROOT / "TimeXer/dataset/EPF",
        help="Output directory for Dataset_Custom-formatted CSVs.",
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="Download missing raw CSVs directly from Zenodo record 4624805.",
    )
    a = p.parse_args()

    datasets = json.loads((ROOT / "configs/datasets.json").read_text(encoding="utf-8"))
    scalers = json.loads((ROOT / "configs/train_only_scalers.json").read_text(encoding="utf-8"))
    a.source_dir.mkdir(parents=True, exist_ok=True)
    a.dest_dir.mkdir(parents=True, exist_ok=True)

    for row in datasets:
        m = row["market"]
        src = a.source_dir / f"{m}.csv"
        if not src.exists():
            if not a.download:
                raise FileNotFoundError(
                    f"Missing {src}. Download manually from {row['zenodo_url']} "
                    "or pass --download after reviewing Zenodo/provider terms."
                )
            req = urllib.request.Request(row["zenodo_url"], headers={"User-Agent": "ExoCycle-DataPrep"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                src.write_bytes(resp.read())

        got_sha = sha256_file(src)
        if got_sha != row["zenodo_sha256"]:
            raise ValueError(f"{m} Zenodo SHA-256 mismatch: got {got_sha}, expected {row['zenodo_sha256']}")

        raw = pd.read_csv(src)
        c_date, c_x1, c_x2, c_y = ZENODO_MAP[m]
        for col in (c_date, c_x1, c_x2, c_y):
            if col not in raw.columns:
                raise ValueError(f"{m}: expected column {col!r} not found in {list(raw.columns)}")

        out_cols = scalers[m]["columns"]
        out = pd.DataFrame({
            "date": raw[c_date],
            out_cols[0]: raw[c_x1],
            out_cols[1]: raw[c_x2],
            out_cols[2]: raw[c_y],
        })
        assert len(out) == 52416, f"{m}: expected 52416 rows, got {len(out)}"
        dates = pd.DatetimeIndex(pd.to_datetime(out["date"]))
        assert not dates.hasnans and dates.is_unique and np.all(np.diff(dates.asi8) == 3600 * 10**9)

        dest = a.dest_dir / f"{m}.csv"
        out.to_csv(dest, index=False)

        vals = out[out_cols].to_numpy(float)
        b_sha = hashlib.sha256(vals[:41933].tobytes()).hexdigest()
        exact_bounded = b_sha == scalers[m]["bounded_numeric_sha256"]
        note = "exact bounded numeric match" if exact_bounded else row["zenodo_to_benchmark_parity"]
        print(f"{m}: prepared -> {dest} | Zenodo SHA OK | {note}")


if __name__ == "__main__":
    main()
