"""Bounded validation-only entry for the PatchTST calendar control."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'exo'))
from round4b_safe_entry import safe_provider
from round5_calendar import CalendarPatchTST

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError('Audited source mismatch: '+old)
    return source.replace(old, new)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, choices=['NP', 'FR', 'DE'])
    parser.add_argument('--seed', required=True, type=int, choices=[2024, 2025, 2026])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    records = [json.loads(x) for x in (ROOT/'results/runs.jsonl').read_text().splitlines()]
    baseline = next(x for x in records if x.get('tag') == f'PatchTST_{args.dataset}_none_-_s{args.seed}')
    out = ROOT/'results/round5/exp3_calendar'/('smoke' if args.smoke else 'jobs')/f'{args.dataset}_{args.seed}'
    out.mkdir(parents=True, exist_ok=False)
    path = ROOT/'exo/run_exo.py'
    src = path.read_text(encoding='utf8')
    changes = [
        ('df = pd.read_csv(args.root_path + args.data_path)', 'df = pd.read_csv(args.root_path + args.data_path, nrows=41933)'),
        ('n = len(df); ntr = int(n * 0.7); nte = int(n * 0.2)', 'n = 52416; ntr = int(n * 0.7); nte = int(n * 0.2)'),
        ('path = os.path.join(ROOT, "work", "ckpt", tag)', f'path = os.path.join({str(out)!r}, "checkpoints", tag)'),
        ('init_hash = tensor_hash(base.state_dict().values())', f'init_hash = tensor_hash(base.state_dict().values())\n    assert init_hash == {baseline["init_hash"]!r}, "Backbone initialization mismatch"'),
        ('first_batch_hash = tensor_hash([bx, by])', f'first_batch_hash = tensor_hash([bx, by])\n                assert first_batch_hash == {baseline["first_batch_hash"]!r}, "First batch mismatch"'),
        ('model = ExoWrapper(base, cli.module, args.pred_len, n_exo=args.enc_in - 1, W=cli.W, p=cli.p).to(dev)', 'model = CalendarPatchTST(base, args.pred_len, n_exo=args.enc_in - 1).to(dev)'),
        ('loss.backward(); opt.step()', 'loss.backward()\n            if epoch == 0 and i == 0:\n                assert model.calendar.grad is not None and torch.isfinite(model.calendar.grad).all() and model.calendar.grad.abs().max() > 0, "Calendar gradient missing"\n                print("CALENDAR_GRADIENT_MAX", float(model.calendar.grad.abs().max()), flush=True)\n            opt.step()'),
    ]
    for before, after in changes:
        src = replace_once(src, before, after)
    sys.argv = ['run_exo.py', '--data', args.dataset, '--model', 'PatchTST', '--module', 'none', '--seed', str(args.seed), '--out', str(out/'result.jsonl'), '--save_preds', str(out/'preds'), '--heartbeat', str(out/'heartbeat.json'), '--suffix', '_round5calendar']
    if args.smoke:
        sys.argv += ['--epochs', '1']
    namespace = {'__file__': str(path), '__name__': 'round5_calendar_entry', 'CalendarPatchTST': CalendarPatchTST}
    exec(compile(src, str(path), 'exec'), namespace)
    namespace['data_provider'] = safe_provider
    namespace['main']()

if __name__ == '__main__':
    main()
