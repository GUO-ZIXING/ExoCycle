# Environments and Dependency Provenance

## 1. Observed Research Environment

- **Interpreter & OS**: CPython 3.12 on Windows (RTX 5070 Ti Laptop GPU, CUDA 12.8).
- **Core training dependencies** (`requirements.txt`): PyTorch `2.7.1+cu128` installed from the official PyTorch CUDA 12.8 wheel index (`https://download.pytorch.org/whl/cu128`), followed by direct runtime pins (`numpy==1.26.4`, `pandas==2.2.3`, `scipy==1.17.1`, `scikit-learn==1.6.1`, `einops==0.8.2`, `reformer-pytorch==1.4.4`, `sktime==1.3.0`, `matplotlib==3.11.2`, `tqdm==4.70.1`, `sympy==1.14.0`, `patool==4.1.0`).
- **Native NBEATSx overlay** (`requirements-native.txt`): adds `neuralforecast==2.0.1` and `pytorch-lightning==2.5.5`. Constructor defaults are recorded in `native/config.json`.
- **Figure rendering environment** (`requirements-figures.txt`): lightweight `numpy` + `matplotlib` environment (tested with `numpy==2.5.5`, `matplotlib==3.11.2`). Use a separate virtual environment if NumPy 2.x conflicts with training dependencies.

## 2. Dependency Licensing Notice (Including `patool`)

- All direct package licenses were verified from installed wheel metadata (`importlib.metadata`) at the exact observed versions and are tabulated in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
- **GPL-3.0 dependency note**: `patool==4.1.0` is licensed under **GPL-3.0**. ExoCycle's own code does not import, call, or vendor `patool`; it appears in `requirements.txt` solely because MIT-licensed `thuml/Time-Series-Library`'s `data_provider/data_loader.py` imports `data_provider/m4.py`, which has a top-level `import patoolib`. Users who only import `exo/exo_modules.py` or `native/weekly_nbeatsx.py` do not need `patool`.

## 3. Environment Limitations

- `requirements*.txt` list observed direct pins rather than a cross-platform cryptographic lockfile; wheel availability (especially CUDA wheels) depends on OS, Python version, and GPU driver.
- `manifests/observed_packages.json` records the full installed package inventory (excluding local filesystem paths).
- Clean-machine installation from PyPI on Linux/macOS/Windows was not tested during Phase 7B finalization.
- Training runners require an NVIDIA CUDA GPU and `nvidia-smi` (for `exo/gpu_wait.py`); `scripts/evaluate.py` and synthetic interface checks support `--device cpu`.
- Figure scripts request `Arial`; no proprietary font binaries are bundled.
