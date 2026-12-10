"""Isolated Round 5 NBEATSx independent cycle learning-rate entry."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'native'
sys.path[:0] = [str(ROOT/'exo'), str(BASE), str(BASE/'packages')]
from round5_nbeatsx import NBEATSxQabs
from data_adapter import load
from pytorch_lightning.callbacks import Callback

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError('Audited source mismatch: '+old)
    return source.replace(old, new)

class LearningRates(Callback):
    def __init__(self):
        self.history = []
        self.steps = 0

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        rates = [g['lr'] for g in trainer.optimizers[0].param_groups]
        if not self.history or rates != self.history[-1]['rates']:
            self.history.append({'step': trainer.global_step, 'rates': rates})

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.steps = trainer.global_step

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, choices=['NP', 'PJM', 'BE', 'FR', 'DE'])
    parser.add_argument('--seed', required=True, type=int, choices=[2024, 2025, 2026, 2027, 2028])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.seed <= 2026:
        basepath = BASE/'results'/f'weekly_{args.dataset}_{args.seed}_0_full.json'
        baseline = json.loads(basepath.read_text())
    else:
        lines = (ROOT/'results/round4b/runs.jsonl').read_text().splitlines()
        baseline = next(r for r in map(json.loads, lines) if r['round4b_tag']==f'NBEATSx_{args.dataset}_none_s{args.seed}')
    NBEATSxQabs.expected_first_batch_hash = baseline['first_batch_hash']
    out = ROOT/'results/round5/exp2b_nbeatsx'/('smoke' if args.smoke else 'jobs')/f'{args.dataset}_{args.seed}'
    out.mkdir(parents=True, exist_ok=False)
    path = BASE/'weekly_run.py'
    src = path.read_text(encoding='utf8')
    changes = [
        ('started=time.time();info=check(a.dataset)', 'lr_monitor=LearningRates()\n started=time.time();info=check(a.dataset)'),
        ('model=cls(h=24,input_size=168,', 'model=cls(h=24,input_size=168,alias="NBEATSxWeekly",'),
        ("ckdir=ROOT/'work'/'native_checkpoints'/", f"ckdir=pathlib.Path({str(out)!r})/'checkpoints'/"),
        ("path=ROOT/'results'/f'weekly_", f"path=pathlib.Path({str(out)!r})/f'weekly_"),
        ('callbacks=[cb],enable_checkpointing=True', 'callbacks=[cb, lr_monitor],enable_checkpointing=True'),
        ('cb=next(c for c in nf.models[0].trainer_kwargs', 'lr_monitor=next(c for c in nf.models[0].trainer_kwargs["callbacks"] if isinstance(c, LearningRates))\n cb=next(c for c in nf.models[0].trainer_kwargs'),
        ("backbone_hash=hashlib.sha256(b''.join(v.detach().cpu().contiguous().numpy().tobytes() for k,v in model.state_dict().items() if k!='Q')).hexdigest()", "backbone_hash=hashlib.sha256(b''.join(v.detach().cpu().contiguous().numpy().tobytes() for k,v in model.state_dict().items() if k!='Q')).hexdigest()\n assert backbone_hash==expected_hash, 'backbone initialization mismatch'"),
        ("path=pathlib.Path(", "out.update(actual_steps=lr_monitor.steps, lr_trajectory=lr_monitor.history, q_norm=float(torch.linalg.vector_norm(nf.models[0].Q).detach().cpu()))\n v=v.sort_values(['cutoff','ds']); np.savez_compressed(prediction_file,pred=v['NBEATSxWeekly'].to_numpy().reshape(-1,24),true=v['y'].to_numpy().reshape(-1,24))\n path=pathlib.Path("),
    ]
    for before, after in changes:
        src = replace_once(src, before, after)
    def checked(dataset):
        _,_,_,_,tr,end,n = load(dataset)
        if (tr,end,n)!=(36691,41933,52416):
            raise ValueError('Invalid bounded split')
        return {'val_windows':end-tr-23}
    sys.argv = ['weekly_run.py', '--method', 'NBEATSx', '--dataset', args.dataset, '--seed', str(args.seed), '--cycle'] + (['--smoke'] if args.smoke else [])
    ns = {'__file__': str(path), '__name__': 'round5_nbeatsx_entry', 'expected_hash': baseline['backbone_hash'], 'lr_monitor': LearningRates(), 'LearningRates': LearningRates, 'prediction_file': str(out/'predictions.npz')}
    exec(compile(src, str(path), 'exec'), ns)
    ns['check'] = checked
    ns['NBEATSxWeekly'] = NBEATSxQabs
    ns['main']()

if __name__ == '__main__':
    main()
