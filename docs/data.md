# Dataset Acquisition, Preprocessing, and Verification

No raw electricity market CSVs are redistributed in this repository. All five markets (`NP`, `PJM`, `BE`, `FR`, `DE`) must be acquired directly from official upstream sources by the user under applicable Zenodo and market-provider terms.

## 1. Official Source & Acquisition

- **Benchmark paper**: J. Lago, G. Marcjasz, B. De Schutter, and R. Weron, *Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark*, Applied Energy, 293:116983, 2021 (`https://doi.org/10.1016/j.apenergy.2021.116983`).
- **Official open-access data archive**: Zenodo Record `4624805` (`https://doi.org/10.5281/zenodo.4624805`; Zenodo license metadata: `other-open`; underlying electricity market/TSO provider terms also apply).
- **Benchmark toolbox**: `https://github.com/jeslago/epftoolbox` (Apache-2.0 software license; software license does not grant dataset redistribution rights).

After reviewing the Zenodo and market-provider terms, download the five CSVs (`NP.csv`, `PJM.csv`, `BE.csv`, `FR.csv`, `DE.csv`) into `work/raw_zenodo_epf/` (or let `scripts/prepare_epf_data.py --download` fetch them directly from Zenodo) and convert them to the `Dataset_Custom` layout (`date, exog_1, exog_2, OT`):

```sh
python scripts/prepare_epf_data.py --download
python scripts/check_data.py --mode zenodo
```

## 2. Checksums and Parity with Frozen Experimental Benchmark CSVs

`configs/datasets.json` records **both** the official Zenodo `4624805` SHA-256/MD5 checksums and the frozen historical benchmark CSV SHA-256 checksums (`thuml/TimeXer` commit `76011909357972bd55a27adba2e1be994d81b327`, `dataset/EPF/{market}.csv`, which is not redistributed because `thuml/TimeXer` has no root license).

Empirical byte- and value-level verification between Zenodo `4624805` (after column reordering) and the frozen benchmark CSVs yields:

| Market | Zenodo 4624805 SHA-256 (prefix) | Frozen Benchmark SHA-256 (prefix) | Verified Numerical Parity |
|---|---|---|---|
| `NP` | `a077763129e9b01d` | `0388d98d574f4b56` | **Exact match** (`max_abs_diff = 0.0`, identical `bounded_numeric_sha256`). |
| `PJM` | `8596cff7a87cf47f` | `dd3fe28f2bf332dc` | **Numerically equivalent** (`max_abs_diff = 1.14e-13` from decimal text formatting; train mean/std diff = `0.0`). |
| `BE` | `e05ce0b1d869bff2` | `93ca5ab6614adef1` | **Exact match** (`max_abs_diff = 0.0`, identical `bounded_numeric_sha256`). |
| `FR` | `ee8b07cbf9204de8` | `86b7fdc47f71f7bb` | **Exact match** (`max_abs_diff = 0.0`, identical `bounded_numeric_sha256`). |
| `DE` | `e421cf4eb160cecf` | `5819b0b6eff8435e` | **Partial difference (documented limitation):** Price (`OT`) and `Ampirion zonal load forecast` match with `max_abs_diff = 0.0`, but Zenodo `4624805` provides `PV+Wind Forecast` whereas the frozen historical `DE.csv` used in TimeXer/CrossLinear/ExoCycle provides `Wind power forecast`. |

If you independently possess exact copies of the historical benchmark CSVs (e.g., for auditing exact `DE` `Wind power forecast` reproduction), verify them with:

```sh
python scripts/check_data.py --mode exact
```

## 3. Split Boundaries, Scalers, and Timestamp Convention

- **Length**: Every market CSV has exactly `52,416` consecutive hourly rows (`0..52415`), no missing or duplicate timestamps, and finite numeric entries.
- **Chronological half-open boundaries**:
  - Training: `[0, 36691)` (70%)
  - Validation: `[36691, 41933)` (10%; `5,219` rolling 24-hour forecast origins)
  - Held-out test: `[41933, 52416)` (20%; `10,460` rolling 24-hour forecast origins)
- **Scaling**: Per-channel mean and population standard deviation (`StandardScaler`) are fit **exclusively on the training prefix `[0, 36691)`** (`configs/train_only_scalers.json`).
- **Timestamps**: Preserve the naive hourly timestamps from the CSV when computing `hour_of_week = weekday * 24 + hour` (Monday = 0). Do not apply timezone conversion or DST re-localization.
- **Spike thresholds**: The training-prefix spike-threshold medians (`hour_of_week_median`) are excluded from this release to avoid redistributing dataset-derived hourly profiles; they are recomputable directly from the training prefix `[0, 36691)` of each acquired CSV.
