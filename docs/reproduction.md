# Training, Evaluation, and Reproducibility Reference

Run all commands from the repository root after completing setup:

1. `python scripts/fetch_upstream.py` — clones MIT-licensed `thuml/Time-Series-Library@b661491f847f684b57c63d07997f0d30ce8d5604` into gitignored `./TimeXer/` and verifies its MIT `LICENSE`.
2. `python scripts/prepare_epf_data.py --download` — acquires and converts official Zenodo `4624805` EPF CSVs into `./TimeXer/dataset/EPF/` (see [docs/data.md](data.md) for terms and the documented `DE` covariate difference).
3. `python scripts/check_data.py --mode zenodo` (or `--mode exact` if auditing exact historical benchmark CSVs).

## 1. Primary Training Commands (6 Backbones × 5 Markets × 5 Seeds × 2 Variants = 300 Runs)

`scripts/train.py` sets `PYTHONHASHSEED=2024` for every primary run (matching the frozen training runner even for seeds `2025..2028`, while Python, NumPy, and PyTorch use the selected experiment seed).

- **Dry-run (print command)**: `python scripts/train.py --model TimeXer --market DE --variant A168 --seed 2024`
- **Execute**: append `--execute`
- **Five-backbone runner (`TimeXer`, `iTransformer`, `PatchTST`, `DLinear`, `CrossLinear`)**:
  `PYTHONHASHSEED=2024 python exo/run_exo.py --model MODEL --data MARKET --module A --W 168 --seed SEED` (use `--module none` for baseline).
  - `TimeXer`, `iTransformer`, `PatchTST`, `DLinear` use the per-market settings in `configs/backbone_settings.json` (`PER_DATA`).
  - `CrossLinear` uses its official per-market settings (`PER_DATA_CL`).
  - Shared frozen training loop: MSE loss, Adam, up to 10 epochs, early-stopping patience 3 on batch-averaged validation loss, epoch-wise learning-rate halving (`lradj="type1"`).
- **Native NBEATSx runner**:
  `python native/weekly_run.py --method NBEATSx --dataset MARKET --seed SEED [--cycle]`
  - Uses NeuralForecast 2.0.1 native MAE training loss, MSE validation selection, 1,000 steps, identity scaling after training-prefix standardization, batch size 32, `input_size=168`, `h=24`, and historical exogenous `x1, x2`.

## 2. Output Locations

- Five-backbone runner writes `work/ckpt/{tag}/checkpoint.pth`, `results/runs.jsonl`, and validation predictions under `results/round2/preds/`. Example tags: `TimeXer_DE_A_W168_s2024` (A168) and `TimeXer_DE_none_-_s2024` (baseline).
- Native NBEATSx writes `native/work/native_checkpoints/weekly_{market}_{seed}_{0|1}` and `native/results/weekly_{market}_{seed}_{0|1}_full.json`.
- Repeating an identical tag overwrites that local checkpoint and appends a record; use a separate working directory for independent repetitions.

## 3. Portable Evaluation Adapter (`scripts/evaluate.py`)

```sh
python scripts/evaluate.py \
  --model TimeXer --market DE --variant A168 --seed 2024 \
  --checkpoint work/ckpt/TimeXer_DE_A_W168_s2024/checkpoint.pth \
  --split test --output work/evaluation/TimeXer_DE_A168_2024.npz
```

- Accepts primary `baseline`/`A168` checkpoints across all 6 backbones.
- Supports `--split val` (5,219 origins) or `--split test` (10,460 origins), and `--device cuda` or `--device cpu`.
- **Security note**: PyTorch/Lightning checkpoint loading uses Python pickle (`weights_only=False`); load only trusted checkpoints you trained locally.
- Evaluate matched `baseline` and `A168` checkpoints at the same `--batch-size` before computing paired differences.

## 4. Quarantined Round 7 Exploratory Validation Controls

The frozen runner `results/round7_exploratory/scripts/round7_runner.py` reproduces the 43 post-freeze validation-only runs:

- **Control B (`T_dlinear`)**: `PYTHONHASHSEED=2024 python results/round7_exploratory/scripts/round7_runner.py --model DLinear --data DE --variant T_dlinear --seed 2024 --out_root work/round7_repro` (5 markets × 5 seeds).
- **Control A (`A_postnorm`)**: `TimeXer` and `iTransformer` on `PJM`, `FR`, `DE`, seeds `2024..2026`.
- Note: `results/round7_exploratory/scripts/analyze_round7.py` is archival analysis code expecting the historical `preflight.json` and full prediction arrays; frozen Round 7 summary tables are provided independently in `evidence/validation_exploratory/`.

## 5. Honest Reproducibility Limitations

1. **No bundled checkpoints or raw predictions**: Historical SHA-256 inventories in `evidence/historical_verification/` identify the exact 404 checkpoints used for the paper, while binary checkpoint files and raw prediction arrays remain excluded. Retraining on different GPUs, drivers, or PyTorch builds can exhibit minor numerical drift.
2. **Zenodo `DE` covariate difference**: See [docs/data.md](data.md) — official Zenodo `4624805` `DE.csv` provides `PV+Wind Forecast` rather than the `Wind power forecast` column present in the frozen historical `TimeXer` benchmark `DE.csv`. All other markets (`NP`, `BE`, `FR`, `PJM`) are numerically identical (`0.0` or `1.14e-13` float formatting).
3. **Unexercised release-candidate retraining**: In accordance with the experimental freeze, no new training experiments, clean-machine installs from scratch, or full historical checkpoint replays were run during Phase 7B finalization. Only lightweight import, CLI, synthetic CPU zero-cycle forward/gradient parity, and figure rendering checks were executed.
4. **Secondary & external baselines**: `secondary/` entries retain historical pairing prerequisites (see [docs/secondary.md](secondary.md)); external `TiDE` and `XLinear` evaluations are reported as descriptive reference context in `evidence/test/comparison_baselines.csv` and `native/config.json` rather than wired into `scripts/train.py`.
