"""Validation-only screening runner. Never builds the test loader.

Replicates the official Exp_Long_Term_Forecast.train loop (Adam, MSE, lradj type1, EarlyStopping
patience 3 on the official batch-averaged vali loss, 10 epochs) minus the per-epoch test loss.
Same seed order as run.py (random, torch, numpy -> build model -> data), so --module none reproduces
the official training trajectory. Reported Val MSE/MAE are per-sample over the whole val split
(drop_last=False) with the best (early-stopping) checkpoint, on the standardized scale.

Round 2 additions (training path unchanged): BE/FR/DE settings, module AC (=A168 + C), smoke mode
(--epochs), peak-VRAM heartbeat for the scheduler, saved val predictions, and hashes that let paired
runs be verified (code_hash, init_hash of the backbone, first_batch_hash of the loader order).

Round 3 additions (official path and A168 path unchanged when --qlr 1 --seq_len 168): modules G (A', gated
cycle) and GB (A' + B'), --qlr (Q-only Adam param group with lr x qlr; the lradj schedule is applied by the
official adjust_learning_rate and the Q group then keeps its multiplier), --seq_len (lookback ablation; the
official EPF patch_len=24 divides 48/96/168/336, so nothing else changes), --suffix (tag suffix for reruns),
gate values and alpha saved with the val predictions.

Round 4a additions (TimeXer / iTransformer paths unchanged): backbones CrossLinear (official model file copied
unmodified to CrossLinear_official/, official per-dataset EPF settings incl. batch size and learning rate; its training
loop / data loader are the same code as TimeXer's), PatchTST and DLinear (TimeXer repo; no official EPF script ->
TimeXer's per-dataset EPF settings, as for iTransformer). Module "none" or "A" only.

Round 4c additions (all earlier paths unchanged): --qabs (A168-qabs: Q in its own Adam param group at an ABSOLUTE base
lr, e.g. 1e-4 = TimeXer's, implemented as --qlr = qabs / backbone lr, so the official lradj schedule applies to Q as well;
the backbone keeps its official lr and schedule) and module "T" (fixed weekly template control: s * T[hour-of-week],
T from the training split only, see exo_modules.py and train_template()).

Usage: python exo/run_exo.py --data NP --module A --W 168 --seed 2024 [--model TimeXer] [--p 0.3]
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TX = os.path.join(ROOT, "TimeXer")
sys.path.insert(0, HERE)
sys.path.insert(0, TX)
from gpu_wait import wait_gpu  # noqa: E402
from data_provider.data_factory import data_provider  # noqa: E402
from utils.tools import EarlyStopping, adjust_learning_rate  # noqa: E402
from models import TimeXer, iTransformer, PatchTST, DLinear  # noqa: E402
from exo_modules import ExoWrapper, cycle_index  # noqa: E402

# Official EPF settings from TimeXer/scripts/forecast_exogenous/EPF/TimeXer.sh (others = run.py defaults,
# e.g. d_ff=2048 where the script does not set it). iTransformer has no official EPF script in this repo:
# it reuses the TimeXer per-dataset settings.
PER_DATA = {
    "NP": dict(e_layers=3, d_ff=512, batch_size=4),
    "PJM": dict(e_layers=3, d_ff=2048, batch_size=16),
    "BE": dict(e_layers=2, d_ff=512, batch_size=16),
    "FR": dict(e_layers=2, d_ff=2048, batch_size=16),
    "DE": dict(e_layers=1, d_ff=2048, batch_size=4),
}
# Official CrossLinear EPF settings: CrossLinear_official/EPF_CrossLinear.sh (training: run.py defaults = 10 epochs,
# patience 3, MSE, Adam, lradj type1 -- the same loop as TimeXer's).
PER_DATA_CL = {
    "NP": dict(patch_len=16, d_model=768, d_ff=2048, alpha=1.0, beta=1.0, batch_size=8, learning_rate=1e-3),
    "PJM": dict(patch_len=16, d_model=1024, d_ff=4096, alpha=1.0, beta=1.0, batch_size=4, learning_rate=1e-3),
    "BE": dict(patch_len=24, d_model=1024, d_ff=2048, alpha=1.0, beta=1.0, batch_size=8, learning_rate=1e-3),
    "FR": dict(patch_len=24, d_model=1024, d_ff=2048, alpha=2.0, beta=1.0, batch_size=16, learning_rate=1e-4),
    "DE": dict(patch_len=16, d_model=1024, d_ff=2048, alpha=2.0, beta=1.0, batch_size=16, learning_rate=1e-3),
}
MODELS = ["TimeXer", "iTransformer", "CrossLinear", "PatchTST", "DLinear"]


def model_class(name):
    if name == "CrossLinear":  # load the unmodified official file under the module name "models.CrossLinear"
        import importlib.util
        if "models.CrossLinear" not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                "models.CrossLinear", os.path.join(ROOT, "CrossLinear_official", "models", "CrossLinear.py"))
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            sys.modules["models.CrossLinear"] = mod
        return sys.modules["models.CrossLinear"]
    return {"TimeXer": TimeXer, "iTransformer": iTransformer, "PatchTST": PatchTST, "DLinear": DLinear}[name]


CODE_FILES = [os.path.join(HERE, "run_exo.py"), os.path.join(HERE, "exo_modules.py"),
              os.path.join(ROOT, "CrossLinear_official", "models", "CrossLinear.py")]


def code_hash():
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update(open(f, "rb").read())
    return h.hexdigest()[:12]


def tensor_hash(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def make_args(data, model):
    a = dict(task_name="long_term_forecast", is_training=1, model=model, data="custom",
             root_path=os.path.join(TX, "dataset", "EPF") + os.sep, data_path=f"{data}.csv",
             features="MS", target="OT", freq="h", seq_len=168, label_len=48, pred_len=24,
             seasonal_patterns="Monthly", enc_in=3, dec_in=3, c_out=1, d_model=512, n_heads=8,
             d_layers=1, factor=1, dropout=0.1, embed="timeF", activation="gelu",
             output_attention=False, use_norm=1, patch_len=24, num_workers=0, train_epochs=10,
             patience=3, learning_rate=1e-4, lradj="type1", use_amp=False, augmentation_ratio=0,
             inverse=False, use_gpu=True, gpu=0, use_multi_gpu=False, moving_avg=25, distil=True,
             channel_independence=1, num_class=1)
    a.update(PER_DATA[data])
    if model == "CrossLinear":
        a.update(PER_DATA_CL[data])
    return SimpleNamespace(**a)


def train_template(train_set, W=168):
    """centred mean of the standardized (official scaler, fit on train) target per hour-of-week, TRAINING split only"""
    y = np.asarray(train_set.data_x[:, -1], dtype=np.float64)
    idx = cycle_index(torch.tensor(train_set.data_stamp, dtype=torch.float32), W).numpy()
    T = np.bincount(idx, weights=y, minlength=W) / np.bincount(idx, minlength=W)
    return T - T.mean()


def make_optimizer(model, lr, qlr=1.0):
    """qlr == 1: the official single-group Adam. Otherwise Q gets its own group at lr x qlr."""
    if qlr == 1.0:
        return torch.optim.Adam(model.parameters(), lr=lr)
    rest = [q for n_, q in model.named_parameters() if n_ != "Q"]
    return torch.optim.Adam([{"params": rest}, {"params": [model.Q], "lr": lr * qlr, "lr_mult": qlr}], lr=lr)


def adjust_lr(opt, epoch, args):
    adjust_learning_rate(opt, epoch, args)  # official: sets every group to the scheduled lr
    for g_ in opt.param_groups:
        if "lr_mult" in g_:
            g_["lr"] *= g_["lr_mult"]


def batch_out(model, bx, by, bxm, bym, args, dev):
    bx, by, bxm, bym = bx.float().to(dev), by.float().to(dev), bxm.float().to(dev), bym.float().to(dev)
    dec = torch.zeros_like(by[:, -args.pred_len:, :])
    dec = torch.cat([by[:, :args.label_len, :], dec], dim=1)
    out = model(bx, bxm, dec, bym)[:, -args.pred_len:, -1:]
    return out, by[:, -args.pred_len:, -1:]


def evaluate(model, loader, args, dev, crit, keep=False):
    """(official batch-averaged MSE used for early stopping, per-sample MSE, per-sample MAE[, preds, trues, gates])."""
    model.eval()
    bl, se, ae, n, P, T, G = [], 0.0, 0.0, 0, [], [], []
    with torch.no_grad():
        for bx, by, bxm, bym in loader:
            o, y = batch_out(model, bx, by, bxm, bym, args, dev)
            o, y = o.cpu(), y.cpu()
            bl.append(crit(o, y).item())
            se += ((o - y) ** 2).sum().item(); ae += (o - y).abs().sum().item(); n += o.numel()
            if keep:
                P.append(o[..., 0].numpy()); T.append(y[..., 0].numpy())
                if getattr(model, "use_G", False):
                    G.append(model.last_g.cpu().numpy())
    model.train()
    res = (float(np.average(bl)), se / n, ae / n)
    return res + (np.concatenate(P), np.concatenate(T), np.concatenate(G) if G else None) if keep else res


def heartbeat(path, tag, start):
    if path is None:
        return
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(dict(tag=tag, pid=os.getpid(), t=time.time() - start,
                       reserved_mb=torch.cuda.memory_reserved() / 2**20,
                       max_reserved_mb=torch.cuda.max_memory_reserved() / 2**20), f)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=list(PER_DATA))
    ap.add_argument("--model", default="TimeXer", choices=MODELS)
    ap.add_argument("--module", default="none", choices=["none", "A", "B", "C", "AC", "G", "GB", "T"])
    ap.add_argument("--qlr", type=float, default=1.0, help="lr multiplier for the target cycle Q only")
    ap.add_argument("--qabs", type=float, default=None, help="absolute base lr for Q only (A168-qabs); sets qlr = qabs / lr")
    ap.add_argument("--seq_len", type=int, default=168)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--test_save", action="store_true", help="dev check only: save preds in smoke mode too")
    ap.add_argument("--W", type=int, default=168)
    ap.add_argument("--p", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--epochs", type=int, default=None, help="override train_epochs (smoke tests only)")
    ap.add_argument("--stage", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "runs.jsonl"))
    ap.add_argument("--heartbeat", default=None, help="json file the scheduler reads for live VRAM")
    ap.add_argument("--save_preds", default=os.path.join(ROOT, "results", "round2", "preds"))
    cli = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "2024", "set PYTHONHASHSEED=2024"
    parts = {"A": [f"W={cli.W}"], "B": [f"W={cli.W}"], "C": [f"p={cli.p}"], "AC": [f"W={cli.W}", f"p={cli.p}"],
             "G": [f"W={cli.W}"], "GB": [f"W={cli.W}"], "T": [f"W={cli.W}"]}.get(cli.module, [])
    if cli.qabs is not None:
        assert cli.module == "A" and cli.qlr == 1.0, "--qabs is A168-qabs (module A, no --qlr)"
        lr0 = make_args(cli.data, cli.model).learning_rate  # pure config lookup, no RNG
        assert abs(cli.qabs - lr0) > 1e-15, "Q lr equals the backbone lr: A168-qabs == A168, reuse the A168 run"
        cli.qlr = cli.qabs / lr0
        parts.append(f"qabs={cli.qabs:g}")
    elif cli.qlr != 1.0:
        assert cli.module in ("A", "G", "GB"), "--qlr needs a target cycle"
        parts.append(f"qlr={cli.qlr:g}")
    if cli.seq_len != 168:
        parts.append(f"L={cli.seq_len}")
    param = ",".join(parts) or "-"
    smoke = cli.epochs is not None
    tag = (f"{cli.model}_{cli.data}_{cli.module}_{param.replace('=', '').replace(',', '')}_s{cli.seed}" + cli.suffix
           + ("_smoke" if smoke else ""))
    print("RUN", tag, "code", code_hash(), flush=True)
    wait_gpu()
    start = time.time()

    random.seed(cli.seed); torch.manual_seed(cli.seed); np.random.seed(cli.seed)
    args = make_args(cli.data, cli.model)
    args.seq_len = cli.seq_len
    assert cli.model != "TimeXer" or args.seq_len % args.patch_len == 0, "official rule: seq_len multiple of patch_len"
    if smoke:
        args.train_epochs = cli.epochs
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    base = model_class(cli.model).Model(args).float()
    init_hash = tensor_hash(base.state_dict().values())
    rng_before = torch.get_rng_state().clone()
    model = ExoWrapper(base, cli.module, args.pred_len, n_exo=args.enc_in - 1, W=cli.W, p=cli.p).to(dev)
    assert torch.equal(rng_before, torch.get_rng_state()), "wrapper construction consumed CPU RNG"
    assert tensor_hash(base.state_dict().values()) == init_hash, "wrapper changed backbone init"
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    train_set, train_loader = data_provider(args, "train")
    val_set, val_loader = data_provider(args, "val")
    assert val_loader.drop_last is False
    model.train_std = float(np.std(train_set.data_x[:, -1]))
    if model.use_T:
        assert cli.W == 168
        model.set_template(train_template(train_set, cli.W))  # training-set std of the (scaled) target, for the gate
    # target-channel / timestamp sanity: target is last column; cycle index matches real (naive, official)
    # timestamps on BOTH train and val splits
    import pandas as pd
    df = pd.read_csv(args.root_path + args.data_path)
    assert list(df.columns)[-1] == args.target
    n = len(df); ntr = int(n * 0.7); nte = int(n * 0.2)
    ts_all = pd.to_datetime(df.date)
    for split, st, b1 in [("train", train_set, 0), ("val", val_set, ntr - args.seq_len)]:
        ts = ts_all.iloc[b1:b1 + len(st.data_stamp)]
        idx = cycle_index(torch.tensor(st.data_stamp, dtype=torch.float32), 168).numpy()
        assert (idx == (ts.dt.dayofweek * 24 + ts.dt.hour).values).all(), f"cycle index mismatch ({split})"

    path = os.path.join(ROOT, "work", "ckpt", tag)
    os.makedirs(path, exist_ok=True)
    opt = make_optimizer(model, args.learning_rate, cli.qlr)
    groups0 = [dict(n_params=sum(q.numel() for q in g_["params"]), lr=g_["lr"]) for g_ in opt.param_groups]
    crit = nn.MSELoss()
    es = EarlyStopping(patience=args.patience, verbose=True)
    t0 = time.time()
    epochs_run, epoch_times, curve, first_batch_hash = 0, [], [], None
    for epoch in range(args.train_epochs):
        model.train(); losses = []; te = time.time()
        for i, (bx, by, bxm, bym) in enumerate(train_loader):
            if first_batch_hash is None:
                first_batch_hash = tensor_hash([bx, by])
            opt.zero_grad()
            o, y = batch_out(model, bx, by, bxm, bym, args, dev)
            loss = crit(o, y); losses.append(loss.item())
            loss.backward(); opt.step()
            if i % 200 == 0:
                heartbeat(cli.heartbeat, tag, start)
        vl, vmse, vmae = evaluate(model, val_loader, args, dev, crit)
        heartbeat(cli.heartbeat, tag, start)
        # official loop iterates the test loader here; each DataLoader iteration draws one int64 base seed
        # from the global torch RNG. Burn the same draw (no test data touched) to keep RNG streams aligned.
        torch.empty((), dtype=torch.int64).random_()
        epochs_run = epoch + 1
        epoch_times.append(round(time.time() - te, 1)); curve.append(round(vl, 6))
        print(f"Epoch {epoch+1} ({time.time()-te:.0f}s) train {np.average(losses):.6f} vali {vl:.6f} "
              f"val_mse {vmse:.6f} val_mae {vmae:.6f}", flush=True)
        es(vl, model, path)
        if es.early_stop:
            print("Early stopping"); break
        adjust_lr(opt, epoch + 1, args)
    train_time = time.time() - t0
    model.load_state_dict(torch.load(os.path.join(path, "checkpoint.pth")))
    vl, vmse, vmae, P, T, Gv = evaluate(model, val_loader, args, dev, crit, keep=True)
    rec = dict(tag=tag, stage=cli.stage, model=cli.model, module=cli.module, param=param, data=cli.data,
               seed=cli.seed, val_mse=vmse, val_mae=vmae, val_loss_official=vl,
               train_time_s=round(train_time, 1), epochs=epochs_run, best_epoch=int(np.argmin(curve)) + 1,
               epoch_times_s=epoch_times, val_curve=curve, params=n_params,
               peak_reserved_mb=round(torch.cuda.max_memory_reserved() / 2**20, 1),
               peak_allocated_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1),
               code_hash=code_hash(), init_hash=init_hash, first_batch_hash=first_batch_hash,
               finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    if cli.seq_len != 168 or cli.qlr != 1.0 or cli.module in ("G", "GB") or cli.suffix:
        rec.update(seq_len=cli.seq_len, qlr=cli.qlr, param_groups_at_start=groups0, suffix=cli.suffix)
    if cli.qabs is not None:
        rec.update(qabs=cli.qabs, backbone_lr=args.learning_rate)
    if model.use_T:
        rec.update(s=float(model.s), template_std=float(model.T.std(unbiased=False)), template_hash=tensor_hash([model.T]))
    if model.use_A:
        rec["Q_absmax"] = float(model.Q.abs().max())
    extra = {"Q": model.Q.detach().cpu().numpy()} if model.use_A else {}
    if model.use_T:
        extra.update(T=model.T.cpu().numpy(), s=np.float32(float(model.s)))
    if model.use_G:
        rec.update(gate_w=model.gate_w.detach().cpu().tolist(), gate_b=float(model.gate_b), train_std=model.train_std,
                   gate_val_mean=float(Gv.mean()), gate_val_p10=float(np.quantile(Gv, .1)), gate_val_p90=float(np.quantile(Gv, .9)))
        extra.update(g=Gv.astype(np.float32), gate_w=model.gate_w.detach().cpu().numpy())
    if model.use_Bp:
        rec["alpha"] = model.alpha().detach().cpu().tolist()
        extra.update(alpha=model.alpha().detach().cpu().numpy(), Qx=model.Qx.detach().cpu().numpy())
    if (not smoke or cli.test_save) and cli.save_preds:
        os.makedirs(cli.save_preds, exist_ok=True)
        np.savez_compressed(os.path.join(cli.save_preds, tag + ".npz"), pred=P.astype(np.float32),
                            true=T.astype(np.float32), **extra)
    print("RESULT", json.dumps(rec), flush=True)
    os.makedirs(os.path.dirname(cli.out), exist_ok=True)
    with open(cli.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
