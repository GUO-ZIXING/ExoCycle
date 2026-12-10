# Licensing, Separation of Components, and Lawful Integration

This repository cleanly separates original ExoCycle contributions from third-party code, runtime dependencies, and external market datasets.

## 1. Original ExoCycle Contributions — MIT License

All original ExoCycle source code, scripts, configurations, aggregate numerical evaluation summaries, and documentation authored for this repository are licensed under the **MIT License** ([LICENSE](../LICENSE)).

## 2. Resolution of Upstream `TimeXer` Licensing (Lawful MIT Integration)

During earlier release review, the standalone `thuml/TimeXer` repository (`https://github.com/thuml/TimeXer`, commit `76011909357972bd55a27adba2e1be994d81b327`) was found to have **no root `LICENSE` file** (the GitHub license API returned HTTP 404). Under default copyright law, unlicensed repositories cannot be redistributed or modified without permission.

This release resolves that issue completely without altering any frozen scientific implementation:

1. **Zero redistribution of `thuml/TimeXer`**: No files from `thuml/TimeXer` are included, vendored, staged, or fetched by default in this release. Commit `76011909357972bd55a27adba2e1be994d81b327` is recorded solely as historical experimental provenance in `configs/upstream.json`.
2. **Lawful MIT-licensed backbone provider (`thuml/Time-Series-Library`)**: The same copyright holder (`THUML @ Tsinghua University`) officially distributes the identical model and layer implementations under the **MIT License** in `https://github.com/thuml/Time-Series-Library` (`Copyright (c) 2021 THUML @ Tsinghua University`, verified at commit `b661491f847f684b57c63d07997f0d30ce8d5604`; verbatim license preserved in [third_party/Time-Series-Library-LICENSE.txt](../third_party/Time-Series-Library-LICENSE.txt)).
3. **Verified line-for-line identity (`0 diff lines`)**: Automated diff verification confirmed **0 differing lines** between `thuml/Time-Series-Library@b661491f847f684b57c63d07997f0d30ce8d5604` and the historical checkout across:
   - `models/TimeXer.py`, `models/iTransformer.py`, `models/PatchTST.py`, `models/DLinear.py`
   - `layers/Embed.py`, `layers/SelfAttention_Family.py`, `layers/Transformer_EncDec.py`, `layers/Autoformer_EncDec.py`, `layers/Conv_Blocks.py`
   - `utils/timefeatures.py`, `utils/masking.py::TriangularCausalMask`
   - `data_provider/data_factory.py::data_provider`, `data_provider/data_loader.py::Dataset_Custom`
   - `utils/tools.py::EarlyStopping` and `adjust_learning_rate` (`lradj="type1"` is mathematically identical).
4. **Wrapper helper provenance (`exo/exo_modules.py` and `results/round7_exploratory/scripts/round7_runner.py`)**: The small out-of-place Non-stationary Transformer normalization operations and `iTransformer`/`PatchTST` sub-module calls (`_itr_forecast_nonorm`, `_ptst_forecast_nonorm`) correspond to THUML's MIT-licensed `Time-Series-Library`, `iTransformer` (`Copyright (c) 2022 THUML @ Tsinghua University`), and `Nonstationary_Transformers` (`Copyright (c) 2022 THUML @ Tsinghua University`). All three verbatim MIT license texts are preserved in `third_party/` and attributed in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
5. **On-demand integration**: `python scripts/fetch_upstream.py` clones MIT-licensed `thuml/Time-Series-Library@b661491f847f684b57c63d07997f0d30ce8d5604` into the gitignored `./TimeXer/` directory and verifies its MIT `LICENSE` file, enabling frozen `exo/run_exo.py` and `scripts/evaluate.py` to run unmodified.

## 3. Other Third-Party Components

| Component | Version / Commit | License | Handling |
|---|---|---|---|
| `CrossLinear` (`mumiao2000/CrossLinear`) | `d22366e2f59ced560a02b2b1c7cc673e3c02a13f` | MIT (`Copyright © 2025 LINKE Lab`) | Unmodified model, script, and `LICENSE.md` retained in `CrossLinear_official/`. |
| `NeuralForecast` (`Nixtla/neuralforecast`) | `v2.0.1` | Apache-2.0 (`Copyright 2024 Nixtla`) | Installed via `pip` (`requirements-native.txt`); not vendored. `native/weekly_nbeatsx.py` subclasses `NBEATSx`. |
| `CycleNet` (`ACAT-SCUT/CycleNet`) | Paper (NeurIPS 2024) | Apache-2.0 | Scientific method attribution only; no source code copied or vendored. |
| `epftoolbox` (`jeslago/epftoolbox`) | Official benchmark | Apache-2.0 (software) | Referenced for benchmark protocol and Zenodo data acquisition; not vendored. |
| Python packages | See `THIRD_PARTY_NOTICES.md` | BSD-3-Clause / MIT / Apache-2.0 / PSF / MPL-2.0; **`patool==4.1.0` is GPL-3.0** | Installed externally by the user. `patool` is pulled in only by Time-Series-Library's unused M4 loader (`data_provider/m4.py`) and is not used or vendored by ExoCycle. |

## 4. Datasets and Figure-Source Data Excerpts

The five electricity price benchmark datasets (`NP`, `PJM`, `BE`, `FR`, `DE`) are published on Zenodo (`10.5281/zenodo.4624805`) under the `other-open` license classification, and underlying market/TSO provider terms may also apply. Because redistribution rights for raw data and row-level trajectory excerpts remain unclear:

- **Excluded**: All raw market CSVs, `figures/editable/fig1_week.csv`, `figures/editable/fig1_lags.csv`, `figures/editable/fig2_window.csv`, `figures/editable/fig5_case_*.csv`, `configs/train_only_spike_thresholds.json`, pre-publication `figures/reference/*.pdf`, and all checkpoints/prediction arrays.
- **Included**: Official acquisition instructions (`docs/data.md`), preprocessing script (`scripts/prepare_epf_data.py`), checksums (`configs/datasets.json`), training-only channel normalization constants (`configs/train_only_scalers.json`), and legally shareable aggregate experimental results (`evidence/`, `figures/editable/`).
