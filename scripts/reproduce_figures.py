"""Render all scientific figures whose inputs are available.

Always renders figures backed by legally shareable aggregate results bundled in
this release:
  - Fig. 3 (primary 30-cell test summary heatmap)
  - Fig. 4 (design ablations, amplitude-lr coupling, val-to-test transfer)
  - Fig. 5a (additive holiday vs. non-holiday test MSE decomposition)
  - Fig. S1 (30-cell temporal uncertainty forest plot)
  - Fig. S2 (chronological 70/10/20 split coverage)

Automatically renders additional figures when optional locally regenerated
data-derived inputs exist in figures/editable/:
  - Fig. 1 (run scripts/build_fig1_inputs.py after acquiring EPF data)
  - Fig. 2 (requires locally generated fig2_window.csv from acquired DE data + checkpoint)
  - Full Fig. 5 (requires locally generated fig5_case_*.csv from acquired EPF data + checkpoints)
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    for name in ["exports", "editable", "previews", "qa"]:
        (ROOT / "figures" / name).mkdir(exist_ok=True)

    subprocess.run([sys.executable, str(ROOT / "figures/scripts/plots.py")], cwd=ROOT, check=True)
    if (ROOT / "figures/editable/fig2_window.csv").exists():
        subprocess.run([sys.executable, str(ROOT / "figures/scripts/architecture.py")], cwd=ROOT, check=True)
    else:
        print(
            "[SKIP] Fig. 2 (fig2_architecture): excluded dataset excerpt figures/editable/fig2_window.csv "
            "not present locally. Learned Q weights remain bundled in figures/editable/fig2_Q.csv."
        )
    subprocess.run([sys.executable, str(ROOT / "figures/scripts/batch2_plots.py")], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
