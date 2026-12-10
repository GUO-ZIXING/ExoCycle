"""Quarantined Round 7 validation-only exploratory runner.

Strictly isolated from frozen Round 1-6 code and artifacts:
- Does NOT modify exo/exo_modules.py, exo/run_exo.py, TimeXer/models/*, or any frozen results.
- Never builds or accesses any test DataLoader or test targets.
- Supports exactly two approved Round 7 exploratory variants:
    1. Control B (variant="T_dlinear"): DLinear + scaled static training weekly template (s * T),
       s initialized at 0, T constructed exclusively from training split [0, 36691).
    2. Control A (variant="A_postnorm"): TimeXer / iTransformer + target-only post-normalization
       RCF-style weekly cycle Q (zero-initialized, +168 params), applied inside instance-normalized
       target coordinates while leaving historical exogenous covariates unmodified.
- Saves all checkpoints, validation predictions, logs, and JSONL records strictly under
  results/round7_exploratory/.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
EXO_DIR = os.path.join(ROOT, "exo")
TX_DIR = os.path.join(ROOT, "TimeXer")
sys.path.insert(0, EXO_DIR)
sys.path.insert(0, TX_DIR)

from data_provider.data_factory import data_provider  # noqa: E402
from exo_modules import cycle_index  # noqa: E402
from run_exo import (  # noqa: E402
    PER_DATA,
    adjust_lr,
    batch_out,
    evaluate,
    make_args,
    model_class,
    tensor_hash,
    train_template,
)
from utils.tools import EarlyStopping  # noqa: E402


def round7_code_hash():
    h = hashlib.sha256()
    for p in [
        os.path.join(HERE, "round7_runner.py"),
        os.path.join(EXO_DIR, "exo_modules.py"),
        os.path.join(EXO_DIR, "run_exo.py"),
    ]:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Round7Wrapper(nn.Module):
    """Quarantined wrapper for Round 7 Control B (T_dlinear) and Control A (A_postnorm)."""

    def __init__(self, base, variant, pred_len, n_exo, W=168):
        super().__init__()
        self.base = base
        self.variant = variant
        self.pred_len = pred_len
        self.n_exo = n_exo
        self.W = W
        self.kind = type(base).__module__.split(".")[-1]

        if variant == "T_dlinear":
            assert self.kind == "DLinear", f"T_dlinear requires DLinear, got {self.kind}"
            assert W == 168
            self.use_T = True
            self.use_A = False
            self.use_G = False
            self.wrap_norm = False
            # Zero-initialized scalar s (consumes zero RNG) + non-trainable training template buffer T
            self.s = nn.Parameter(torch.zeros(()))
            self.register_buffer("T", torch.zeros(W))
        elif variant == "A_postnorm":
            assert self.kind in ("TimeXer", "iTransformer"), (
                f"A_postnorm requires TimeXer or iTransformer, got {self.kind}"
            )
            assert W == 168
            self.use_T = False
            self.use_A = True
            self.use_G = False
            self.wrap_norm = True
            # Zero-initialized target-only weekly vector Q (consumes zero RNG)
            self.Q = nn.Parameter(torch.zeros(W))
            if self.kind == "TimeXer":
                assert base.use_norm, "official EPF TimeXer config uses use_norm=1"
                base.use_norm = 0
        else:
            raise ValueError(f"Unsupported Round 7 variant: {variant}")

    def set_template(self, T):
        with torch.no_grad():
            self.T.copy_(torch.as_tensor(T, dtype=self.T.dtype, device=self.T.device))

    def _itr_forecast_nonorm(self, x, x_mark_enc):
        """Official iTransformer.forecast() minus its in-place normalization/denormalization."""
        b = self.base
        N = x.shape[-1]
        enc_out = b.enc_embedding(x, x_mark_enc)
        enc_out, _ = b.encoder(enc_out, attn_mask=None)
        dec_out = b.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        return dec_out[:, -self.pred_len:, :]

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.variant == "T_dlinear":
            idx_in = cycle_index(x_mark_enc, self.W)
            exo, tgt = x_enc[..., :-1], x_enc[..., -1:]
            tgt = tgt - (self.s * self.T[idx_in]).unsqueeze(-1)
            x = torch.cat([exo, tgt], dim=-1)
            out = self.base(x, x_mark_enc, x_dec, x_mark_dec)
            idx_out = cycle_index(x_mark_dec[:, -self.pred_len:], self.W)
            t_out = self.s * self.T[idx_out]
            return torch.cat([out[..., :-1], out[..., -1:] + t_out.unsqueeze(-1)], dim=-1)

        # Control A: target-only post-normalization RCF-style placement
        # 1. Exact official Non-stationary Transformer normalization on raw x_enc BEFORE Q enters
        means = x_enc.mean(1, keepdim=True).detach()
        x_norm = x_enc - means
        stdev = torch.sqrt(torch.var(x_norm, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_norm = x_norm / stdev

        # 2. Subtract target-only Q inside normalized target coordinates; keep exogenous covariates untouched
        idx_in = cycle_index(x_mark_enc, self.W)
        exo_norm, tgt_norm = x_norm[..., :-1], x_norm[..., -1:]
        tgt_norm = tgt_norm - self.Q[idx_in].unsqueeze(-1)
        x_in = torch.cat([exo_norm, tgt_norm], dim=-1)

        # 3. Invoke non-normalizing backbone core
        if self.kind == "iTransformer":
            out_norm = self._itr_forecast_nonorm(x_in, x_mark_enc)
        else:
            out_norm = self.base(x_in, x_mark_enc, x_dec, x_mark_dec)

        # 4. Restore target-only Q inside normalized coordinates
        idx_out = cycle_index(x_mark_dec[:, -self.pred_len:], self.W)
        q_out = self.Q[idx_out]
        out_norm = torch.cat([out_norm[..., :-1], out_norm[..., -1:] + q_out.unsqueeze(-1)], dim=-1)

        # 5. Official inverse denormalization using unmodified input stats
        c = out_norm.shape[-1]
        return out_norm * stdev[:, :, -c:] + means[:, :, -c:]


def run_single(model_name, market, variant, seed, out_root, expected_init=None, expected_fb=None):
    assert os.environ.get("PYTHONHASHSEED") == "2024", "set PYTHONHASHSEED=2024"
    tag = f"{model_name}_{market}_{variant}_s{seed}_round7"
    ckpt_dir = os.path.join(out_root, "ckpt", tag)
    preds_dir = os.path.join(out_root, "preds")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(preds_dir, exist_ok=True)

    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    args = make_args(market, model_name)
    assert args.seq_len == 168 and args.pred_len == 24 and args.train_epochs == 10 and args.patience == 3
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()

    base = model_class(model_name).Model(args).float()
    init_hash = tensor_hash(base.state_dict().values())
    if expected_init is not None:
        assert init_hash == expected_init, f"init_hash mismatch for {tag}: {init_hash} != {expected_init}"

    rng_before = torch.get_rng_state().clone()
    model = Round7Wrapper(base, variant, args.pred_len, n_exo=args.enc_in - 1, W=168).to(dev)
    assert torch.equal(rng_before, torch.get_rng_state()), "wrapper construction consumed CPU RNG"
    assert tensor_hash(base.state_dict().values()) == init_hash, "wrapper mutated backbone init"
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Validation-only data providers (NEVER builds test loader)
    train_set, train_loader = data_provider(args, "train")
    val_set, val_loader = data_provider(args, "val")
    assert val_loader.drop_last is False
    assert len(train_set.data_x) == 36691, f"unexpected train_len {len(train_set.data_x)}"
    assert len(val_set) == 5219, f"unexpected val_origins {len(val_set)}"

    if model.use_T:
        T_vec = train_template(train_set, 168)
        model.set_template(T_vec)

    # Verify timestamp -> hour-of-week alignment on train & val (without reading test targets)
    csv_path = os.path.join(args.root_path, args.data_path)
    df = pd.read_csv(csv_path, usecols=["date", args.target])
    assert len(df) == 52416
    ntr = int(len(df) * 0.7)
    ts_all = pd.to_datetime(df["date"])
    for split, st, b1 in [("train", train_set, 0), ("val", val_set, ntr - args.seq_len)]:
        ts = ts_all.iloc[b1 : b1 + len(st.data_stamp)]
        idx = cycle_index(torch.tensor(st.data_stamp, dtype=torch.float32), 168).numpy()
        assert (idx == (ts.dt.dayofweek * 24 + ts.dt.hour).values).all(), f"cycle index mismatch ({split})"

    opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    crit = nn.MSELoss()
    es = EarlyStopping(patience=args.patience, verbose=False)

    t0 = time.time()
    epochs_run, epoch_times, curve, first_batch_hash = 0, [], [], None
    for epoch in range(args.train_epochs):
        model.train()
        losses = []
        te = time.time()
        for bx, by, bxm, bym in train_loader:
            if first_batch_hash is None:
                first_batch_hash = tensor_hash([bx, by])
                if expected_fb is not None:
                    assert first_batch_hash == expected_fb, (
                        f"first_batch_hash mismatch for {tag}: {first_batch_hash} != {expected_fb}"
                    )
            opt.zero_grad()
            o, y = batch_out(model, bx, by, bxm, bym, args, dev)
            loss = crit(o, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss in {tag} epoch {epoch + 1}: {loss.item()}")
            losses.append(loss.item())
            loss.backward()
            opt.step()

        vl, vmse, vmae = evaluate(model, val_loader, args, dev, crit)
        if not (np.isfinite(vl) and np.isfinite(vmse) and np.isfinite(vmae)):
            raise RuntimeError(f"Non-finite validation metric in {tag} epoch {epoch + 1}")
        # Match official DataLoader RNG alignment (burns 1 int64 draw without touching test data)
        torch.empty((), dtype=torch.int64).random_()
        epochs_run = epoch + 1
        epoch_times.append(round(time.time() - te, 1))
        curve.append(round(vl, 6))
        print(
            f"[{tag}] Epoch {epoch + 1:2d} ({time.time() - te:5.1f}s) "
            f"train={np.average(losses):.6f} vali={vl:.6f} val_mse={vmse:.6f} val_mae={vmae:.6f}",
            flush=True,
        )
        es(vl, model, ckpt_dir)
        if es.early_stop:
            print(f"[{tag}] Early stopping at epoch {epoch + 1}", flush=True)
            break
        adjust_lr(opt, epoch + 1, args)

    train_time = time.time() - t0
    ckpt_path = os.path.join(ckpt_dir, "checkpoint.pth")
    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    vl, vmse, vmae, P, Y, _ = evaluate(model, val_loader, args, dev, crit, keep=True)

    extra = {}
    rec = dict(
        tag=tag,
        control="B" if variant == "T_dlinear" else "A",
        model=model_name,
        variant=variant,
        data=market,
        seed=seed,
        val_mse=float(vmse),
        val_mae=float(vmae),
        val_loss_official=float(vl),
        train_time_s=round(train_time, 2),
        epochs=epochs_run,
        best_epoch=int(np.argmin(curve)) + 1,
        epoch_times_s=epoch_times,
        val_curve=curve,
        params=n_params,
        peak_reserved_mb=round(torch.cuda.max_memory_reserved() / 2**20, 1),
        peak_allocated_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        code_hash=round7_code_hash(),
        config_hash=hashlib.sha256(json.dumps(vars(args), sort_keys=True, default=str).encode()).hexdigest()[:16],
        dataset_sha256=file_sha256(csv_path)[:16],
        init_hash=init_hash,
        first_batch_hash=first_batch_hash,
        checkpoint_sha256=file_sha256(ckpt_path)[:16],
        finished=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    if model.use_T:
        rec.update(
            s=float(model.s.detach().cpu()),
            template_std=float(model.T.std(unbiased=False).cpu()),
            template_hash=tensor_hash([model.T]),
        )
        extra.update(T=model.T.detach().cpu().numpy(), s=np.float32(float(model.s.detach().cpu())))
    if model.use_A:
        q_np = model.Q.detach().cpu().numpy()
        rec.update(
            Q_absmax=float(np.abs(q_np).max()),
            Q_l2=float(np.linalg.norm(q_np)),
            Q_std=float(np.std(q_np)),
        )
        extra.update(Q=q_np)

    pred_path = os.path.join(preds_dir, tag + ".npz")
    np.savez_compressed(pred_path, pred=P.astype(np.float32), true=Y.astype(np.float32), **extra)
    rec["pred_sha256"] = file_sha256(pred_path)[:16]

    out_jsonl = os.path.join(out_root, "runs.jsonl")
    with open(out_jsonl, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"DONE {tag} | val_mse={vmse:.6f} val_mae={vmae:.6f} time={train_time:.1f}s", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["DLinear", "TimeXer", "iTransformer"])
    ap.add_argument("--data", required=True, choices=list(PER_DATA))
    ap.add_argument("--variant", required=True, choices=["T_dlinear", "A_postnorm"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out_root", default=os.path.join(ROOT, "results", "round7_exploratory"))
    ap.add_argument("--expected_init", default=None)
    ap.add_argument("--expected_fb", default=None)
    cli = ap.parse_args()
    run_single(cli.model, cli.data, cli.variant, cli.seed, cli.out_root, cli.expected_init, cli.expected_fb)


if __name__ == "__main__":
    main()
