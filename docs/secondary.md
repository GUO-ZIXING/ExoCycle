# Secondary Archival Entries

The original `CalendarPatchTST` (`exo/round5_calendar.py`, `secondary/round5_calendar_train.py`) and native `NBEATSx-qabs` (`exo/round5_nbeatsx.py`, `secondary/round5_nbeatsx_train.py`) integrations are included for inspection and transparency. Their model computations are preserved verbatim; only import root paths in the archival training adapters were made repository-relative.

## Prerequisites and Limitations

- **CalendarPatchTST**: Retains strict initialization and first-batch hash pairing guards against prior `PatchTST` baseline records in `results/runs.jsonl`. Run the matching `PatchTST` baseline via `scripts/train.py --execute` first, then run:
  `PYTHONHASHSEED=2024 python secondary/round5_calendar_train.py --dataset DE --seed 2024`
  (Evaluated on `NP`, `FR`, `DE`, seeds `2024..2026`).
- **Native NBEATSx-qabs**: Expects prior `NBEATSx` baseline records in `native/results/weekly_{market}_{seed}_0_full.json` for seeds `2024..2026`, and historical `results/round4b/runs.jsonl` records for seeds `2027..2028`:
  `python secondary/round5_nbeatsx_train.py --dataset DE --seed 2024`
  The public primary dispatcher does not synthesize historical `round4b` pairing records.
- **CrossLinear-qabs**: Uses the frozen five-backbone runner directly:
  `PYTHONHASHSEED=2024 python exo/run_exo.py --model CrossLinear --data DE --module A --qabs 0.0001 --seed 2024`
  (`FR` is an alias of primary `A168` because its official CrossLinear learning rate is already `1e-4`).
- **External reference baselines (`TiDE`, `XLinear`)**: Numerical results (`evidence/test/comparison_baselines.csv`) and training settings (`native/config.json`) are provided as descriptive reference context only; their training pipelines are outside the primary portable dispatcher.
