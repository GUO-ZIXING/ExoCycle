"""Fetch the pinned MIT-licensed thuml/Time-Series-Library backbone provider.

Installs thuml/Time-Series-Library at the verified commit into an ignored runtime
directory (default: ./TimeXer, matching the frozen runner import path without
modifying frozen scientific code). Never fetches or redistributes unlicensed
thuml/TimeXer source code.
"""
from pathlib import Path
import argparse
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description="Fetch pinned MIT-licensed Time-Series-Library.")
    p.add_argument(
        "--dest",
        type=Path,
        default=ROOT / "TimeXer",
        help="Destination directory (default: ignored ./TimeXer runtime path).",
    )
    a = p.parse_args()
    upstream = json.loads((ROOT / "configs/upstream.json").read_text(encoding="utf-8"))
    row = next(r for r in upstream if r["name"] == "Time-Series-Library")
    dest = a.dest.resolve()
    if dest.exists():
        actual = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
        if actual != row["revision"]:
            raise ValueError(
                f"Existing checkout at {dest} is at {actual}, expected {row['revision']}; "
                "use a clean directory."
            )
    else:
        subprocess.run(["git", "clone", "--no-checkout", row["url"], str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "--detach", row["revision"]], check=True)
    lic = dest / "LICENSE"
    if not lic.exists() or "MIT License" not in lic.read_text(encoding="utf-8", errors="replace"):
        raise RuntimeError(f"Expected MIT LICENSE file missing or unexpected in {dest}")
    print(f"Verified {row['name']} ({row['license']}) @ {row['revision']} -> {dest}")


if __name__ == "__main__":
    main()
