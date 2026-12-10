# Numerical Evidence and Verification

## 1. Legally Shareable Frozen Numerical Summaries (`evidence/`)

All CSVs under `evidence/test/` and `evidence/validation_exploratory/` are original aggregate experimental evaluation results produced by the ExoCycle study:

- `evidence/test/primary_summary.csv`: 60 rows (30 model–market cells × 2 metrics: MSE and MAE). Negative changes favor A168.
  - `DLinear + A168` improves MSE and MAE in 5/5 seeds across all 5 markets (`-6.87%` to `-10.27%` mean ΔMSE).
  - 15/30 primary MSE cells meet favorable seed replication (negative mean ΔMSE and ≥ 4/5 improved seeds), 4/30 adverse, 11/30 mixed.
  - 11/30 pointwise 95% temporal block-bootstrap MSE intervals lie strictly below zero, 2 strictly above zero, and 17 span zero.
  - 4/6 backbones (`DLinear`, `TimeXer`, `iTransformer`, `NBEATSx`) satisfy cross-market replication (≥ 2 of `BE`, `FR`, `DE` favorable).
- `evidence/test/paired.csv`, `summary.csv`, `secondary_summary.csv`, `temporal_uncertainty.csv`, `comparison_baselines.csv`, `configuration_summary.csv`: complete paired seed-level and aggregate test evidence across all 404 unique checkpoint evaluations.
- `evidence/validation_exploratory/`: quarantined Round 7 validation-only evidence (`43` runs: Control A post-normalization and Control B static-template DLinear), strictly separated from held-out test summaries.

## 2. Historical Verification vs. Release Verification

- `evidence/historical_verification/` preserves sanitized records of the original Round 6/Round 7 audits (with all private local filesystem paths stripped to repo-relative POSIX paths). Their recorded checkpoint and prediction SHA-256 hashes identify the archived binary artifacts from the original study—not files bundled in this public release.
- `manifests/source_mapping.json` maps release files back to their research sources and original SHA-256 hashes, proving that all frozen scientific implementations (`exo/exo_modules.py`, `exo/run_exo.py`, `native/weekly_nbeatsx.py`, `native/weekly_run.py`, `CrossLinear_official/models/CrossLinear.py`, etc.) are preserved byte for byte.
- `manifests/release_sha256.json` verifies every tracked file in the public release candidate.

## 3. Running Release Verification

```sh
python scripts/verify_release.py
```

(Pass `--allow-local-upstream` after running `scripts/fetch_upstream.py` or generating local figures.)

`scripts/verify_release.py` validates:
1. Required legal files (`LICENSE`, `CITATION.cff`, `THIRD_PARTY_NOTICES.md`, `third_party/*-LICENSE.txt`).
2. Absence of unlicensed `TimeXer/` source trees, raw EPF CSVs, excluded figure-source data excerpts, and pre-publication reference PDFs.
3. Exact SHA-256 manifest match and byte-for-byte preservation of frozen scientific implementations.
4. Primary result row counts and key summary invariants (`60` rows, `30` MSE cells, `15` favorable, `5/5` DLinear, `300` matrix entries).
5. Hardened scan for local filesystem paths (including JSON-escaped backslashes) and credential patterns.
