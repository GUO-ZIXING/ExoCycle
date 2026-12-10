"""Evaluate an explicitly supplied trusted checkpoint on chronological rolling origins.

Release adapter. Matches the frozen primary input construction and float64 metrics.
No model fitting. Requires locally acquired EPF files and the matching environment.
"""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'exo'),str(ROOT/'native'),str(ROOT/'TimeXer')]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True,choices=['TimeXer','iTransformer','PatchTST','DLinear','CrossLinear','NBEATSx'])
    p.add_argument('--market',required=True,choices=['NP','PJM','BE','FR','DE'])
    p.add_argument('--variant',required=True,choices=['baseline','A168'])
    p.add_argument('--seed',type=int,choices=range(2024,2029),required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--split',choices=['val','test'],required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.batch_size<1: p.error('batch size must be positive')
    if a.output.suffix != '.npz': p.error('output must end in .npz')
    if a.output.exists() or a.output.with_suffix('.json').exists(): raise FileExistsError(a.output)
    import numpy as np,pandas as pd,torch
    import run_exo
    from utils.timefeatures import time_features
    sc=json.loads((ROOT/'configs/train_only_scalers.json').read_text())[a.market]
    end=41933 if a.split=='val' else 52416
    frame=pd.read_csv(ROOT/f'TimeXer/dataset/EPF/{a.market}.csv',nrows=end)
    assert len(frame)==end
    values=(frame[sc['columns']].to_numpy(float)-np.array(sc['mean']))/np.array(sc['scale'])
    dates=pd.DatetimeIndex(pd.to_datetime(frame.date))
    marks=time_features(dates,freq='h').T.astype('float32')
    how=(dates.dayofweek*24+dates.hour).to_numpy(dtype='int64')
    begin=36691 if a.split=='val' else 41933
    origins=np.arange(begin,end-24+1,dtype=np.int64)
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    state=state.get('state_dict',state)
    if a.model=='NBEATSx':
        from weekly_nbeatsx import NBEATSxWeekly
        from neuralforecast.losses.pytorch import MSE
        net=NBEATSxWeekly(h=24,input_size=168,apply_cycle=a.variant=='A168',max_steps=1000,
            valid_loss=MSE(),hist_exog_list=['x1','x2'],scaler_type='identity',random_seed=a.seed,
            early_stop_patience_steps=3,enable_progress_bar=False,logger=False)
    else:
        cfg=run_exo.make_args(a.market,a.model)
        net=run_exo.ExoWrapper(run_exo.model_class(a.model).Model(cfg).float(),
             'A' if a.variant=='A168' else 'none',24,2,W=168)
    net.load_state_dict(state,strict=True)
    net.to(a.device).eval(); predictions=[]
    with torch.inference_mode():
        for pos in range(0,len(origins),a.batch_size):
            ids=origins[pos:pos+a.batch_size]
            tensor=lambda x,dtype=torch.float32:torch.tensor(np.stack(x),dtype=dtype,device=a.device)
            x=tensor([values[o-168:o] for o in ids])
            if a.model=='NBEATSx':
                idx=tensor([how[o-168:o+24] for o in ids],torch.long).unsqueeze(-1)
                out=net(dict(insample_y=x[:,:,-1],insample_mask=torch.ones_like(x[:,:,-1]),
                    hist_exog=x[:,:,:-1],futr_exog=idx,stat_exog=None)).reshape(-1,24)
            else:
                dec=torch.cat([tensor([values[o-48:o] for o in ids]),torch.zeros(len(ids),24,3,device=a.device)],dim=1)
                out=net(x,tensor([marks[o-168:o] for o in ids]),dec,tensor([marks[o-48:o+24] for o in ids]))[:,-24:,-1]
            assert torch.isfinite(out).all()
            predictions.append(out.cpu().numpy())
    pred=np.concatenate(predictions)
    true=np.stack([values[o:o+24,-1] for o in origins]).astype(np.float32)
    err=pred.astype(float)-true.astype(float)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,pred=pred,true=true,origins=origins)
    record=dict(model=a.model,market=a.market,seed=a.seed,variant=a.variant,split=a.split,
        origin_count=len(origins),mse=float(np.mean(err**2)),mae=float(np.mean(abs(err))),
        checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest())
    a.output.with_suffix('.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record))
if __name__=='__main__': main()
