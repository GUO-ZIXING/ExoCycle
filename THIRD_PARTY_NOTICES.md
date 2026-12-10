# Third-Party Notices and License Attribution

Original ExoCycle source code, scripts, configurations, and documentation authored for this repository are licensed under the **MIT License** (see [LICENSE](LICENSE)). Third-party repositories, runtime dependencies, and external benchmark datasets remain governed by their respective licenses and terms summarized below.

## 1. Upstream Model & Benchmark Repositories

| Component | Upstream Repository & Exact Revision / Version | License | Copyright / Attribution | Integration Status in This Release |
|---|---|---|---|---|
| **Time-Series-Library** (`TimeXer`, `iTransformer`, `PatchTST`, `DLinear`, `layers/*`, `data_provider/*`, `utils/*`) | https://github.com/thuml/Time-Series-Library @ `b661491f847f684b57c63d07997f0d30ce8d5604` | **MIT** ([saved copy](third_party/Time-Series-Library-LICENSE.txt)) | Copyright (c) 2021 THUML @ Tsinghua University | **Not vendored.** Fetched locally on demand via `scripts/fetch_upstream.py` into ignored `TimeXer/`. Verified line-for-line identical (0 diff lines) on all 4 models, all 5 required layer modules, `utils/timefeatures.py`, `data_provider/data_factory.py::data_provider`, and `data_provider/data_loader.py::Dataset_Custom`. Out-of-place Non-stationary normalization and `iTransformer`/`PatchTST` sub-module calls in `exo/exo_modules.py` and `results/round7_exploratory/scripts/round7_runner.py` follow this MIT-licensed THUML interface. |
| **iTransformer** & **Nonstationary_Transformers** | https://github.com/thuml/iTransformer · https://github.com/thuml/Nonstationary_Transformers | **MIT** ([iTransformer](third_party/iTransformer-LICENSE.txt), [Nonstationary](third_party/Nonstationary_Transformers-LICENSE.txt)) | Copyright (c) 2022 THUML @ Tsinghua University | **Not vendored.** Original MIT-licensed upstream sources for `iTransformer` and Non-stationary Transformer instance normalization. |
| **CrossLinear** | https://github.com/mumiao2000/CrossLinear @ `d22366e2f59ced560a02b2b1c7cc673e3c02a13f` | **MIT** ([saved copy](CrossLinear_official/LICENSE.md)) | Copyright (c) 2025 LINKE Lab | Unmodified `CrossLinear.py`, `EPF_CrossLinear.sh`, and `LICENSE.md` retained in `CrossLinear_official/` under MIT terms. |
| **NeuralForecast** (`NBEATSx` native integration) | https://github.com/Nixtla/neuralforecast @ `v2.0.1` | **Apache-2.0** ([saved copy](third_party/neuralforecast-LICENSE.txt)) | Copyright 2024 Nixtla | **Not vendored.** Installed as an external Python dependency (`requirements-native.txt`). `native/weekly_nbeatsx.py` subclasses `neuralforecast.models.NBEATSx` without copying upstream source code. |
| **CycleNet (RCF scientific method)** | https://github.com/ACAT-SCUT/CycleNet (Lin et al., NeurIPS 2024) | **Apache-2.0** ([saved copy](third_party/CycleNet-LICENSE.txt)) | CycleNet Authors | **Not vendored.** Scientific foundation for zero-initialized residual cycle subtraction/restoration; no CycleNet source code is copied or redistributed. |
| **epftoolbox** (benchmark software & documentation) | https://github.com/jeslago/epftoolbox (Lago et al., *Applied Energy* 2021) | **Apache-2.0** ([saved copy](third_party/epftoolbox-LICENSE.txt)) | Jesus Lago et al. | **Not vendored.** Benchmark reference and official data documentation. Software license does not grant dataset redistribution rights. |
| **EPF Benchmark Datasets** (`NP`, `PJM`, `BE`, `FR`, `DE`) | https://doi.org/10.5281/zenodo.4624805 | **Zenodo `other-open`** (underlying market/TSO provider terms also apply) | Lago et al. (2021) & respective electricity market operators | **Excluded.** Neither raw CSVs nor dataset trajectory excerpts are redistributed. See `docs/data.md` and `scripts/prepare_epf_data.py`. |
| **thuml/TimeXer** (historical experimental checkout only) | https://github.com/thuml/TimeXer @ `76011909357972bd55a27adba2e1be994d81b327` | **No root LICENSE observed** (GitHub `/license` returned HTTP 404; all rights reserved by default) | Wang et al. / THUML (NeurIPS 2024) | **Excluded and NOT redistributed.** Recorded solely as historical experimental provenance. This public release integrates the MIT-licensed `thuml/Time-Series-Library` equivalent instead (see `docs/licensing.md`). |

## 2. Direct Python Package Dependencies (Verified at Observed Versions)

Licenses below were verified directly from installed distribution metadata (`importlib.metadata`) at the exact versions recorded in `requirements.txt`, `requirements-native.txt`, and `requirements-figures.txt`. None of these packages are vendored in this repository; users install them independently.

| Package | Observed Version | Verified License | Scope / Notes |
|---|---|---|---|
| `torch` | `2.7.1+cu128` | BSD-3-Clause | Core PyTorch runtime (CUDA 12.8 wheel). |
| `numpy` | `1.26.4` (train) / `2.5.5` (figures) | BSD-3-Clause (with bundled 0BSD/MIT/Zlib/CC0 components in wheels) | Numerical array computing. |
| `pandas` | `2.2.3` | BSD-3-Clause | Tabular data and timestamp handling. |
| `scipy` | `1.17.1` | BSD-3-Clause | Required by Time-Series-Library layers. |
| `scikit-learn` | `1.6.1` | BSD-3-Clause | `StandardScaler` for training-only normalization. |
| `einops` | `0.8.2` | MIT | Required by Time-Series-Library layers. |
| `reformer-pytorch` | `1.4.4` | MIT | Top-level import in Time-Series-Library `layers/SelfAttention_Family.py`. |
| `sktime` | `1.3.0` | BSD-3-Clause | Top-level import in Time-Series-Library `data_provider/data_loader.py`. |
| `matplotlib` | `3.11.2` | Matplotlib License (PSF-based) | Figure rendering and Time-Series-Library `utils/tools.py`. |
| `tqdm` | `4.70.1` | MPL-2.0 AND MIT | Progress utilities. |
| `sympy` | `1.14.0` | BSD-3-Clause | Required by PyTorch / Time-Series-Library environment. |
| `patool` | `4.1.0` | **GPL-3.0** | **Important notice:** Not imported by ExoCycle code directly; imported at top level by Time-Series-Library `data_provider/m4.py` (pulled in by `data_loader.py`). Not vendored here. Users with GPL-3.0 compliance constraints should evaluate their own runtime environment obligations or avoid invoking Time-Series-Library's `data_loader.py` wrapper when using standalone `exo/exo_modules.py`. |
| `neuralforecast` | `2.0.1` | Apache-2.0 | Native NBEATSx baseline & A168 training (`requirements-native.txt`). |
| `pytorch-lightning` | `2.5.5` | Apache-2.0 | Training loop and `ModelCheckpoint` for native NBEATSx (`requirements-native.txt`). |

Full observed package inventories (including transitive dependencies) are recorded in `manifests/observed_packages.json`. Exact upstream license retrieval checksums are recorded in `manifests/license_checks.json`.
