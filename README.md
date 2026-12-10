# ExoCycle

Official research code and frozen evaluation artifacts for:

> **When 168 Parameters Help: Understanding Periodic Prior–Backbone Complementarity in Exogenous Electricity Price Forecasting**

ExoCycle evaluates **A168**, a target-only weekly residual prior for hourly rolling 24-hour electricity price forecasting. A single zero-initialized vector of 168 parameters is indexed by the actual hour of the week (`weekday * 24 + hour`, Monday = 0). The historical target cycle is subtracted before backbone instance normalization and the future target cycle is restored after denormalization, while historical exogenous covariates retain their observed values.

## Main Findings

In the frozen held-out test evaluation (404 unique checkpoint evaluations across 5 markets and 5 random seeds):

- **DLinear + A168** reduced mean standardized MSE by **6.87–10.27%** across all five markets (`NP`, `PJM`, `BE`, `FR`, `DE`), improving both MSE and MAE in all 25 seed–market pairs.
- **Four of six backbones** (`DLinear`, `TimeXer`, `iTransformer`, `NBEATSx`) satisfied the declared cross-market MSE replication criterion (≥ 2 of `BE`, `FR`, `DE` with negative mean ΔMSE and ≥ 4/5 improved seeds).
- **TimeXer + A168** reduced mean MAE in all five markets, whereas **CrossLinear + A168** on `DE` increased mean MSE by **8.97%**, illustrating architecture- and metric-dependent behavior.
- **Round 7** (`evidence/validation_exploratory/`) contains 43 quarantined post-freeze **validation-only** runs (static-template Control B and post-normalization Control A) kept strictly separate from held-out test evidence.

## Licensing & Separation of Components

- **Original ExoCycle code, scripts, configurations, aggregate evaluation tables, and documentation**: licensed under the **MIT License** ([LICENSE](LICENSE)).
- **Third-party backbones & libraries**: strictly separated and NOT relicensed.
  - `thuml/Time-Series-Library` (`b661491f847f684b57c63d07997f0d30ce8d5604`, **MIT License**, Copyright (c) 2021 THUML @ Tsinghua University) provides the lawful runtime implementations of `TimeXer`, `iTransformer`, `PatchTST`, `DLinear`, `layers/*`, `data_provider/*`, and `utils/*` (verified 0 diff lines against the historical experimental checkout). Fetched locally on demand via `scripts/fetch_upstream.py` into gitignored `TimeXer/`.
  - `CrossLinear_official/` retains the unmodified **MIT-licensed** CrossLinear model (`d22366e2f59ced560a02b2b1c7cc673e3c02a13f`, Copyright (c) 2025 LINKE Lab) with its original [LICENSE.md](CrossLinear_official/LICENSE.md).
  - `NeuralForecast` (`v2.0.1`, **Apache-2.0**) is installed as an external Python dependency for `NBEATSx`.
  - **No unlicensed `thuml/TimeXer` source code, no raw market CSVs, and no dataset trajectory excerpts are redistributed in this repository.**
- Full third-party notices, dependency license audit (including a notice regarding `patool==4.1.0` GPL-3.0 imported by Time-Series-Library's M4 loader), and provenance details are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [docs/licensing.md](docs/licensing.md).

## Quick Start

Use Python 3.12 in a clean virtual environment. Experiments used PyTorch 2.7.1 with CUDA 12.8 on an RTX 5070 Ti Laptop GPU.

```sh
python -m venv .venv
# Activate .venv using your shell's activation command.
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt

# 1. Fetch pinned MIT-licensed thuml/Time-Series-Library into gitignored ./TimeXer/
python scripts/fetch_upstream.py

# 2. Acquire & preprocess official EPF data from Zenodo 10.5281/zenodo.4624805
#    (Review Zenodo & market-provider terms in docs/data.md first.)
python scripts/prepare_epf_data.py --download
python scripts/check_data.py --mode zenodo

# 3. Verify release integrity and manifests (add --allow-local-upstream after step 1)
python scripts/verify_release.py --allow-local-upstream
```

For native `NBEATSx`, install the native overlay:

```sh
python -m pip install -r requirements-native.txt
```

See [docs/data.md](docs/data.md) for dataset hashes, exact vs. Zenodo parity (including the documented `DE` covariate difference), and [docs/environment.md](docs/environment.md) for full dependency provenance.

## Reproduce a Primary Configuration

`scripts/train.py` prints the exact command by default; pass `--execute` to run it locally.

```sh
python scripts/train.py --model TimeXer --market DE --variant A168 --seed 2024
python scripts/train.py --model TimeXer --market DE --variant A168 --seed 2024 --execute
python scripts/train.py --model TimeXer --market DE --variant baseline --seed 2024 --execute
python scripts/train.py --model NBEATSx --market DE --variant A168 --seed 2024 --execute
```

`configs/primary_matrix.json` enumerates all 300 primary configurations (6 models × 5 markets × 5 seeds `2024..2028` × `{baseline, A168}`). See [docs/reproduction.md](docs/reproduction.md) for full details.

## Evaluate a Locally Trained Checkpoint

```sh
python scripts/evaluate.py \
  --model TimeXer --market DE --variant A168 --seed 2024 \
  --checkpoint work/ckpt/TimeXer_DE_A_W168_s2024/checkpoint.pth \
  --split test --output work/evaluation/TimeXer_DE_A168_2024.npz
```

Supply only a trusted checkpoint created by the matching training command. The evaluator preserves chronological rolling origins, uses training-only scalers, and computes standardized-scale MSE and MAE in `float64`.

## Reproduce Scientific Figures

```sh
python -m pip install -r requirements-figures.txt
python scripts/reproduce_figures.py
```

- **Immediately reproducible from bundled legally shareable aggregate results** (no external dataset or checkpoints required): **Fig. 3** (all panels), **Fig. 4** (all panels a–d), **Fig. 5 Panel a** (additive holiday vs. non-holiday decomposition, exported as `fig5a_holiday_decomp.{pdf,svg}`), **Fig. S1** (all panels a–b), and **Fig. S2**.
- **Cannot currently be reproduced from bundled inputs alone (excluded dataset profiles & trajectory excerpts)**:
  - **Fig. 1 (Panels a–b)** (`fig1_motivation`): requires locally acquired `DE.csv` (`fig1_week.csv` and `fig1_lags.csv` are excluded); regenerable without checkpoints via `python scripts/build_fig1_inputs.py` followed by `python scripts/reproduce_figures.py`. (Note: official Zenodo `DE.csv` supplies `PV+Wind Forecast` whereas the historical TimeXer benchmark `DE.csv` supplies `Wind power forecast`.)
  - **Fig. 2 (Panels a–c)** (`fig2_architecture`): `fig2_Q.csv` (the 168 learned weights of `Q`) and `figures/scripts/architecture.py` are bundled, but `fig2_window.csv` (192-hour standardized observed DE price/load/wind excerpt) is excluded due to unclear third-party data redistribution rights; full rendering requires locally acquired DE data and a locally trained `TimeXer/DE/2024` checkpoint.
  - **Fig. 5 (Panels b–d)** (`fig5_cases_holidays` case trajectories): `fig5_case_typical.csv`, `fig5_case_holiday.csv`, and `fig5_case_nonholiday.csv` (72-hour observed price trajectories + model predictions) are excluded due to unclear third-party data redistribution rights and excluded prediction arrays; full 4-panel rendering requires locally acquired EPF data and locally trained checkpoints. See [docs/figures.md](docs/figures.md).

## Repository Layout

```text
LICENSE                      MIT License (original ExoCycle code & docs)
THIRD_PARTY_NOTICES.md       Verified licenses & copyright notices for all dependencies
CITATION.cff                 Machine-readable citation metadata (CFF 1.2.0)
exo/                         Frozen A168 wrapper and five-backbone training runner
native/                      Frozen NBEATSx subclass and native trainer
CrossLinear_official/        Unmodified MIT-licensed CrossLinear model and LICENSE.md
configs/                     Upstream commits, dataset hashes, model settings, seeds
scripts/                     Upstream fetch, Zenodo data prep, checks, train, eval, figures
evidence/test/               Frozen held-out numerical summaries (legally shareable)
evidence/validation_exploratory/  Quarantined Round 7 validation-only summaries
evidence/historical_verification/ Sanitized historical audit manifests (SHA-256)
figures/                     Legally shareable aggregate inputs and figure renderers
manifests/                   Release SHA-256 manifest, source mapping, license checks
secondary/                   Archival secondary control entries
third_party/                 Verbatim upstream license texts (MIT / Apache-2.0)
docs/                        Licensing, data, environment, reproduction, figures, protocol
```

## Known Reproducibility Limitations

1. **Exact historical TimeXer `DE.csv` vs. alternative official Zenodo `4624805` `DE.csv`**: Official Zenodo `10.5281/zenodo.4624805` matches the frozen experimental benchmark CSVs bit-for-bit on `NP`, `BE`, and `FR` (`0.0` max absolute difference) and within `1.14e-13` decimal formatting on `PJM` (`0.0` training mean/std difference). On `DE`, target price (`OT`) and `Ampirion zonal load forecast` match with `0.0` difference, **but the two datasets differ in the renewable covariate**: the exact historical TimeXer EPF benchmark `DE.csv` (`sha256: 5819b0b6eff8435e...`) provides `Wind power forecast`, whereas the alternative official Zenodo `4624805` `DE.csv` (`sha256: e421cf4eb160cecf...`) provides `PV+Wind Forecast`. Because `thuml/TimeXer` has no root license, neither dataset is redistributed here; `scripts/check_data.py` explicitly distinguishes `--mode exact` (historical benchmark checksums) from `--mode zenodo` (official Zenodo preprocessed data). See [docs/data.md](docs/data.md).
2. **Excluded checkpoints, predictions, and non-reproducible figure panels from bundled inputs alone**: Full model checkpoints (404 evaluations), raw prediction arrays, and dataset-derived profile/trajectory excerpts (`fig1_week.csv`, `fig1_lags.csv`, `fig2_window.csv`, `fig5_case_*.csv`) are excluded. From bundled inputs alone, **Fig. 1 (Panels a–b)**, **Fig. 2 (Panels a–c)**, and **Fig. 5 (Panels b–d)** cannot be rendered without local data acquisition (and local retraining for Fig. 2 and Fig. 5 Panels b–d).
3. **Environment & hardware variability**: Direct package pins reflect the observed Windows / Python 3.12 / PyTorch 2.7.1+cu128 environment; clean-machine installation from scratch and full 404-run retraining were not executed during release packaging. Note also that `patool==4.1.0` (**GPL-3.0**) is pulled in indirectly at top level by `Time-Series-Library/data_provider/m4.py` (not used or vendored by ExoCycle; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
4. **Secondary archival scripts**: `secondary/round5_calendar_train.py` and `secondary/round5_nbeatsx_train.py` retain historical pairing checks requiring prior baseline records; external `TiDE`/`XLinear` retraining is outside the primary dispatcher.

## Author & Citation

- **Author:** Zixing Guo (Independent Researcher, Yulin, Shaanxi, China) · ORCID: [0009-0008-7250-6250](https://orcid.org/0009-0008-7250-6250)
- **Repository:** https://github.com/GUO-ZIXING/ExoCycle (`v1.0.0`)
- **Citation metadata:** See [CITATION.cff](CITATION.cff) and [references.bib](references.bib). Publication venue details and DOI will be updated upon manuscript publication.
