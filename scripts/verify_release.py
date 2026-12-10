"""Verify release integrity, license compliance, excluded artifacts, and privacy scan."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_RELEASE_FILES = [
    "LICENSE",
    "CITATION.cff",
    "THIRD_PARTY_NOTICES.md",
    "README.md",
    "CrossLinear_official/LICENSE.md",
    "third_party/Time-Series-Library-LICENSE.txt",
    "third_party/iTransformer-LICENSE.txt",
    "third_party/Nonstationary_Transformers-LICENSE.txt",
    "third_party/neuralforecast-LICENSE.txt",
    "third_party/epftoolbox-LICENSE.txt",
    "third_party/CycleNet-LICENSE.txt",
]

EXCLUDED_RELEASE_PATHS = [
    "figures/editable/fig1_week.csv",
    "figures/editable/fig1_lags.csv",
    "figures/editable/fig2_window.csv",
    "figures/editable/fig5_case_typical.csv",
    "figures/editable/fig5_case_holiday.csv",
    "figures/editable/fig5_case_nonholiday.csv",
    "configs/train_only_spike_thresholds.json",
    "TimeXer/dataset/EPF/NP.csv",
    "TimeXer/dataset/EPF/PJM.csv",
    "TimeXer/dataset/EPF/BE.csv",
    "TimeXer/dataset/EPF/FR.csv",
    "TimeXer/dataset/EPF/DE.csv",
]

FROZEN_CORE_FILES = [
    "exo/exo_modules.py",
    "exo/run_exo.py",
    "exo/gpu_wait.py",
    "exo/round4b_safe_data.py",
    "exo/round4b_safe_entry.py",
    "exo/round5_calendar.py",
    "native/weekly_nbeatsx.py",
    "native/weekly_run.py",
    "native/config.json",
    "CrossLinear_official/models/CrossLinear.py",
    "CrossLinear_official/LICENSE.md",
]


def is_release_file(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    rel_posix = str(rel).replace("\\", "/")
    if rel.parts[0] in (".git", "TimeXer", "work"):
        return False
    if "__pycache__" in rel.parts:
        return False
    if any(x in rel.parts for x in ("exports", "previews", "qa")):
        return False
    if rel.parts[:2] == ("figures", "editable") and (
        path.suffix in (".svg", ".drawio")
        or path.name in ("fig1_week.csv", "fig1_lags.csv", "fig2_window.csv")
        or path.name.startswith("fig5_case_")
    ):
        return False
    if path.suffix in (".pyc", ".pth", ".ckpt", ".npz"):
        return False
    if rel_posix.startswith("native/work/") or rel_posix.startswith("native/results/"):
        return False
    return True


def main():
    p = argparse.ArgumentParser(description="Verify ExoCycle public release candidate.")
    p.add_argument("--write-manifest", action="store_true")
    p.add_argument(
        "--allow-local-upstream",
        action="store_true",
        help="Allow a local ignored TimeXer/ checkout and locally generated data/figure files on disk.",
    )
    a = p.parse_args()

    # 1. Required legal & documentation files
    missing_req = [r for r in REQUIRED_RELEASE_FILES if not (ROOT / r).exists()]
    assert not missing_req, f"Missing required release files: {missing_req}"

    # 2. Ensure no unlicensed upstream tree or excluded data/excerpt files are packaged
    if not a.allow_local_upstream:
        assert not (ROOT / "TimeXer").exists(), "Ignored TimeXer/ directory must not be present in clean release tree"
        present_excluded = [r for r in EXCLUDED_RELEASE_PATHS if (ROOT / r).exists()]
        assert not present_excluded, f"Excluded data/excerpt files present: {present_excluded}"
        assert not (ROOT / "figures/reference").exists(), "Pre-publication figures/reference/ must not be packaged"

    # 3. Release file inventory & SHA-256 manifest
    files = sorted(x for x in ROOT.rglob("*") if x.is_file() and is_release_file(x))
    hashes = {
        str(x.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(x.read_bytes()).hexdigest()
        for x in files
        if x != ROOT / "manifests/release_sha256.json"
    }
    target = ROOT / "manifests/release_sha256.json"
    if a.write_manifest:
        target.write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    else:
        recorded = json.loads(target.read_text(encoding="utf-8"))
        assert recorded == hashes, "Release file set or hashes changed"

    # 4. Frozen scientific implementation preservation check
    src_map = {
        r["path"]: r
        for r in json.loads((ROOT / "manifests/source_mapping.json").read_text(encoding="utf-8"))
    }
    for rel in FROZEN_CORE_FILES:
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        expected = src_map[rel]["source_sha256"]
        assert actual == expected, f"Frozen scientific file altered: {rel}"

    # 5. Primary numerical evidence checks
    rows = list(csv.DictReader((ROOT / "evidence/test/primary_summary.csv").open(encoding="utf-8-sig")))
    mse = [r for r in rows if r["metric"] == "mse"]
    assert len(rows) == 60 and len(mse) == 30
    assert sum(r["verdict"] == "favorable replication" for r in mse) == 15
    assert sum(r["model"] == "DLinear" and r["improved"] == "5" for r in mse) == 5
    assert len(json.loads((ROOT / "configs/primary_matrix.json").read_text(encoding="utf-8"))) == 300

    # 6. Hardened privacy/local-path/credential scan (handles JSON-escaped double backslashes too)
    findings = []
    pattern = re.compile(
        r"(?:[A-Z]:[/\\]+(?:Users|ai|home)[/\\]+|\bgzx\b|"
        r"gh[pousr]_[A-Za-z0-9]{25,}|sk-[A-Za-z0-9]{30,}|"
        r"-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----)",
        re.IGNORECASE,
    )
    for path in files:
        if path.suffix.lower() not in (".py", ".json", ".md", ".txt", ".csv", ".bib", ".cff", ".sh"):
            continue
        content = path.read_text(encoding="utf-8-sig")
        if pattern.search(content):
            findings.append(str(path.relative_to(ROOT)).replace("\\", "/"))
    assert not findings, f"Potential private paths or credentials in {findings}"

    print(
        json.dumps(
            dict(
                status="PASS",
                files=len(hashes),
                frozen_core_verified=len(FROZEN_CORE_FILES),
                primary_cells=30,
                configurations=300,
                license="MIT (original ExoCycle code)",
                privacy_scan="hardened patterns passed",
            )
        )
    )


if __name__ == "__main__":
    main()
