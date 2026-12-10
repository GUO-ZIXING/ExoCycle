"""Verify all 43 Round 7 artifacts and compute complete paired validation statistics (CPU-only)."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/round7_exploratory"


def sha16(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main():
    preflight = json.loads((OUT / "preflight.json").read_text(encoding="utf-8"))
    pf_map = {
        (x["model"], x["market"], x["variant"], int(x["seed"])): x
        for x in preflight["matrix"]
    }
    assert len(pf_map) == 43

    runs = {}
    with (OUT / "runs.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["model"], r["data"], r["variant"], int(r["seed"]))
            assert k not in runs, f"Duplicate run: {k}"
            runs[k] = r
    assert len(runs) == 43, f"Expected 43 runs, got {len(runs)}"

    # 1. Verify all 43 checkpoints, predictions, hashes, and exact NPZ metric recomputation
    max_mse_err, max_mae_err = 0.0, 0.0
    total_gpu_s = 0.0
    gpu_by_ctrl = defaultdict(float)
    gpu_by_model = defaultdict(float)

    for k, r in runs.items():
        pf = pf_map[k]
        assert r["init_hash"] == pf["init_hash"], (k, "init_hash")
        assert r["first_batch_hash"] == pf["first_batch_hash"], (k, "first_batch_hash")
        ckpt = OUT / "ckpt" / r["tag"] / "checkpoint.pth"
        pred_npz = OUT / "preds" / f"{r['tag']}.npz"
        assert ckpt.exists() and pred_npz.exists(), (k, "missing files")
        assert sha16(ckpt) == r["checkpoint_sha256"], (k, "ckpt hash")
        assert sha16(pred_npz) == r["pred_sha256"], (k, "pred hash")
        with np.load(pred_npz) as d:
            p, y = d["pred"].astype(np.float64), d["true"].astype(np.float64)
            assert p.shape == y.shape == (5219, 24), (k, p.shape)
            mse_rec = float(np.mean((p - y) ** 2))
            mae_rec = float(np.mean(np.abs(p - y)))
        max_mse_err = max(max_mse_err, abs(mse_rec - r["val_mse"]))
        max_mae_err = max(max_mae_err, abs(mae_rec - r["val_mae"]))
        assert abs(mse_rec - r["val_mse"]) < 1e-6, (k, mse_rec, r["val_mse"])
        assert abs(mae_rec - r["val_mae"]) < 1e-6, (k, mae_rec, r["val_mae"])
        total_gpu_s += float(r["train_time_s"])
        gpu_by_ctrl[r["control"]] += float(r["train_time_s"])
        gpu_by_model[r["model"]] += float(r["train_time_s"])

    # 2. Build paired seed-level table
    paired_rows = []
    for k in sorted(runs.keys(), key=lambda x: (0 if x[2] == "T_dlinear" else 1, x[0], ["NP", "PJM", "BE", "FR", "DE"].index(x[1]), x[3])):
        r = runs[k]
        pf = pf_map[k]
        for ref_name, ref_mse, ref_mae in [
            ("baseline", pf["hist_base_val_mse"], pf["hist_base_val_mae"]),
            ("A168", pf["hist_a168_val_mse"], pf["hist_a168_val_mae"]),
        ]:
            for metric, val, ref in [("mse", r["val_mse"], ref_mse), ("mae", r["val_mae"], ref_mae)]:
                diff = val - ref
                rel = 100.0 * (val / ref - 1.0)
                paired_rows.append(
                    dict(
                        control=r["control"],
                        model=r["model"],
                        market=r["data"],
                        seed=r["seed"],
                        left_variant=r["variant"],
                        right_variant=ref_name,
                        metric=metric,
                        left_val=f"{val:.8f}",
                        right_val=f"{ref:.8f}",
                        diff=f"{diff:.8f}",
                        relative_pct=f"{rel:.4f}",
                        s=f"{r['s']:.6f}" if "s" in r else "",
                        Q_l2=f"{r['Q_l2']:.6f}" if "Q_l2" in r else "",
                        Q_absmax=f"{r['Q_absmax']:.6f}" if "Q_absmax" in r else "",
                        train_time_s=f"{r['train_time_s']:.2f}",
                    )
                )

    with (OUT / "paired_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        w.writeheader()
        w.writerows(paired_rows)

    # 3. Control B summary (5 seeds: mean, SD, median, IQR, min, max, consistency)
    print("\n================ CONTROL B: DLinear + s*T (5 markets x 5 seeds) ================")
    cb_rows = []
    for ref_name in ["baseline", "A168"]:
        print(f"\n--- Control B: T_dlinear vs. {ref_name} ---")
        for m in ["NP", "PJM", "BE", "FR", "DE"]:
            for metric in ["mse", "mae"]:
                sub = [x for x in paired_rows if x["control"] == "B" and x["market"] == m and x["right_variant"] == ref_name and x["metric"] == metric]
                vals = np.array([float(x["relative_pct"]) for x in sub])
                s_vals = np.array([float(x["s"]) for x in sub])
                q25, med, q75 = np.percentile(vals, [25, 50, 75])
                imp = int(np.sum(vals < 0))
                row = dict(
                    market=m,
                    comparison=f"T_dlinear_vs_{ref_name}",
                    metric=metric,
                    n=len(vals),
                    mean_pct=f"{vals.mean():.4f}",
                    sd_pct=f"{vals.std(ddof=1):.4f}",
                    median_pct=f"{med:.4f}",
                    iqr_pct=f"{q75 - q25:.4f}",
                    min_pct=f"{vals.min():.4f}",
                    max_pct=f"{vals.max():.4f}",
                    improved=f"{imp}/5",
                    s_mean=f"{s_vals.mean():.4f}",
                    s_min=f"{s_vals.min():.4f}",
                    s_max=f"{s_vals.max():.4f}",
                    seeds=",".join(f"{v:+.2f}" for v in vals),
                )
                cb_rows.append(row)
                print(
                    f"DLinear {m:3s} {metric.upper():3s} vs {ref_name:8s} | "
                    f"mean={vals.mean():+6.2f}% (SD={vals.std(ddof=1):4.2f}) med={med:+6.2f}% IQR={q75-q25:4.2f} "
                    f"[{vals.min():+6.2f}, {vals.max():+6.2f}] imp={imp}/5 | s={s_vals.mean():.3f} | seeds={[round(float(v),2) for v in vals]}"
                )
    with (OUT / "summary_control_b.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cb_rows[0].keys()))
        w.writeheader()
        w.writerows(cb_rows)

    # 4. Control A summary (3 seeds: all 3 individual values, mean, median, min, max, consistency — NO SD/IQR overinterpretation)
    print("\n================ CONTROL A: TimeXer & iTransformer + A_postnorm (3 markets x 3 seeds) ================")
    ca_rows = []
    for ref_name in ["baseline", "A168"]:
        print(f"\n--- Control A: A_postnorm vs. {ref_name} ---")
        for mod in ["TimeXer", "iTransformer"]:
            for m in ["PJM", "FR", "DE"]:
                for metric in ["mse", "mae"]:
                    sub = [x for x in paired_rows if x["control"] == "A" and x["model"] == mod and x["market"] == m and x["right_variant"] == ref_name and x["metric"] == metric]
                    vals = np.array([float(x["relative_pct"]) for x in sub])
                    ql2 = np.array([float(x["Q_l2"]) for x in sub])
                    imp = int(np.sum(vals < 0))
                    row = dict(
                        model=mod,
                        market=m,
                        comparison=f"A_postnorm_vs_{ref_name}",
                        metric=metric,
                        n=len(vals),
                        s2024_pct=f"{vals[0]:.4f}",
                        s2025_pct=f"{vals[1]:.4f}",
                        s2026_pct=f"{vals[2]:.4f}",
                        mean_pct=f"{vals.mean():.4f}",
                        median_pct=f"{np.median(vals):.4f}",
                        min_pct=f"{vals.min():.4f}",
                        max_pct=f"{vals.max():.4f}",
                        improved=f"{imp}/3",
                        Q_l2_mean=f"{ql2.mean():.4f}",
                    )
                    ca_rows.append(row)
                    print(
                        f"{mod:12s} {m:3s} {metric.upper():3s} vs {ref_name:8s} | "
                        f"seeds=[{vals[0]:+6.2f}, {vals[1]:+6.2f}, {vals[2]:+6.2f}] | "
                        f"mean={vals.mean():+6.2f}% med={np.median(vals):+6.2f}% [{vals.min():+6.2f}, {vals.max():+6.2f}] "
                        f"imp={imp}/3 | Q_l2={ql2.mean():.3f}"
                    )
    with (OUT / "summary_control_a.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ca_rows[0].keys()))
        w.writeheader()
        w.writerows(ca_rows)

    verif = dict(
        runs_completed=43,
        checkpoints_verified=43,
        preds_verified=43,
        hash_pairings_verified=43,
        max_npz_mse_abs_diff=max_mse_err,
        max_npz_mae_abs_diff=max_mae_err,
        total_gpu_s=round(total_gpu_s, 2),
        total_gpu_h=round(total_gpu_s / 3600.0, 4),
        budget_cap_h=9.0,
        gpu_by_control_h={k: round(v / 3600.0, 4) for k, v in gpu_by_ctrl.items()},
        gpu_by_model_h={k: round(v / 3600.0, 4) for k, v in gpu_by_model.items()},
        status="PASS",
    )
    (OUT / "verification.json").write_text(json.dumps(verif, indent=2), encoding="utf-8")
    print("\nVERIFICATION:", json.dumps(verif, indent=2))


if __name__ == "__main__":
    main()
