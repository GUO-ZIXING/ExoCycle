# Scientific Figure Reproduction and Data-Excerpt Scope

`python scripts/reproduce_figures.py` writes vector PDF/SVG exports to gitignored `figures/exports/`, 600 DPI PNG previews to `figures/previews/`, and panel-dimension sanity checks to `figures/qa/`. Rendering never loads model checkpoints or runs inference.

## 1. Immediately Reproducible Figures (Legally Shareable Bundled Inputs)

Running `python scripts/reproduce_figures.py` on a clean checkout renders the following figures directly from bundled aggregate experimental summaries:

| Figure | Bundled CSV Inputs (`figures/editable/`) | Rendered Output (`figures/exports/`) | Content |
|---|---|---|---|
| **Fig. 3** | `fig3_cells.csv` | `fig3_results.{pdf,svg}` | All 30 primary paired test cells, seed counts, temporal CI status, and metric trade-off markers. |
| **Fig. 4** | `fig4_lookback.csv`, `fig4_controls.csv`, `fig4_q_amplitude.csv`, `fig4_transfer.csv` | `fig4_diagnostics.{pdf,svg}` | Lookback dependence, design controls, Q amplitude–learning rate coupling, and validation-to-test transfer. |
| **Fig. 5a** | `fig5_holiday_decomp.csv` | `fig5a_holiday_decomp.{pdf,svg}` | Exact additive statutory-holiday vs. non-holiday test ΔMSE decomposition (percentage points) across all 30 cells. |
| **Fig. S1** | `figS1_forest.csv` | `figS1_temporal_forest.{pdf,svg}` | Complete 30-cell MSE and MAE 95% temporal block-bootstrap intervals. |
| **Fig. S2** | `figS2_splits.csv` | `figS2_split_coverage.{pdf,svg}` | Actual chronological 70/10/20 split coverage and Nov–Feb winter bands. |

## 2. Figures Requiring Locally Acquired EPF Data (Excluded Data Excerpts)

To comply with dataset licensing restrictions (see [docs/licensing.md](licensing.md)), dataset-derived hourly profiles and raw/standardized price trajectory excerpts are **excluded** from this public release:

| Figure | Excluded Input(s) | Status & Local Regeneration Path |
|---|---|---|
| **Fig. 1** (`fig1_motivation`) | `fig1_week.csv`, `fig1_lags.csv` (training-split DE weekly profile and lag-1..336 autocorrelation) | **Regenerable without checkpoints.** After acquiring local EPF data (`docs/data.md`), run `python scripts/build_fig1_inputs.py`, then re-run `python scripts/reproduce_figures.py`. Aggregate `periodicity.csv` summary metrics remain bundled. Note that Zenodo `DE.csv` uses `PV+Wind Forecast` instead of the frozen benchmark `Wind power forecast` column. |
| **Fig. 2** (`fig2_architecture`) | `fig2_window.csv` (192-hour standardized observed DE wind/load/price excerpt) | **Requires acquired DE data + locally trained TimeXer/DE/2024 checkpoint.** The 168 learned weights of `Q` (`fig2_Q.csv`) and the full drawing script (`figures/scripts/architecture.py`) remain bundled. If you generate `figures/editable/fig2_window.csv` locally, `scripts/reproduce_figures.py` will automatically render Fig. 2. |
| **Fig. 5 Panels b–d** (`fig5_cases_holidays`) | `fig5_case_typical.csv`, `fig5_case_holiday.csv`, `fig5_case_nonholiday.csv` (72-hour observed price trajectories + model predictions) | **Requires acquired EPF data + locally trained checkpoints.** Panel a (`fig5_holiday_decomp.csv`) renders automatically as `fig5a_holiday_decomp.{pdf,svg}`. If all three case CSVs are generated locally into `figures/editable/`, `scripts/reproduce_figures.py` automatically renders the full 4-panel `fig5_cases_holidays.{pdf,svg}`. |

## 3. Style, Fonts, and Determinism Notes

- Pre-publication manuscript reference PDFs (`figures/reference/`) are excluded from this code release.
- The plotting scripts request `Arial` to match journal typography; if Arial is unavailable on your OS, Matplotlib falls back to a default sans-serif font, which may slightly shift text placement. No font binaries are bundled.
- `figures/scripts/figure_checks.py` performs a lightweight positive-dimension sanity check on Matplotlib panel bounding boxes; it is narrower in scope than the internal production visual QA audit.
