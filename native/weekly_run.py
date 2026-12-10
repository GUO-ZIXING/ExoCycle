import os,sys,json,pathlib,argparse,time
os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
ROOT=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'packages'))
import numpy as np,pandas as pd,torch
from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATSx,TiDE,TFT
from weekly_nbeatsx import NBEATSxWeekly
from pytorch_lightning.callbacks import ModelCheckpoint
from neuralforecast.losses.pytorch import MSE
from data_adapter import load,check

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--method',choices=['NBEATSx','TiDE','TFT'],required=True);ap.add_argument('--dataset',choices=['NP','PJM','BE','FR','DE'],required=True);ap.add_argument('--seed',type=int,default=2024);ap.add_argument('--cycle',action='store_true');ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
 started=time.time();info=check(a.dataset);df,cols,sc,values,tr,end,n=load(a.dataset);dates=pd.to_datetime(df['date']);data=pd.DataFrame({'unique_id':'series','ds':dates,'y':values[:,-1],'x1':values[:,0],'x2':values[:,1],'hour_of_week':dates.dt.dayofweek*24+dates.dt.hour})
 assert len(data)==end and len(data)-tr==end-tr
 ckdir=ROOT/'work'/'native_checkpoints'/f'weekly_{a.dataset}_{a.seed}_{int(a.cycle)}';ckdir.mkdir(parents=True,exist_ok=True)
 cb=ModelCheckpoint(dirpath=str(ckdir),monitor='ptl/val_loss',mode='min',save_top_k=1,save_last=False)
 assert a.method=='NBEATSx';cls=NBEATSxWeekly
 model=cls(h=24,input_size=168,apply_cycle=a.cycle,max_steps=100 if a.smoke else 1000,valid_loss=MSE(),inference_windows_batch_size=128,hist_exog_list=['x1','x2'],scaler_type='identity',random_seed=a.seed,early_stop_patience_steps=3,callbacks=[cb],enable_checkpointing=True,enable_progress_bar=False,logger=False,accelerator='gpu',devices=1)
 import hashlib
 backbone_hash=hashlib.sha256(b''.join(v.detach().cpu().contiguous().numpy().tobytes() for k,v in model.state_dict().items() if k!='Q')).hexdigest()
 torch.cuda.reset_peak_memory_stats();nf=NeuralForecast(models=[model],freq='h');nf.fit(df=data,val_size=end-tr)
 cb=next(c for c in nf.models[0].trainer_kwargs['callbacks'] if isinstance(c,ModelCheckpoint))
 if not cb.best_model_path:raise RuntimeError('native trainer did not save best validation checkpoint')
 checkpoint=torch.load(cb.best_model_path,map_location='cpu',weights_only=False);nf.models[0].load_state_dict(checkpoint['state_dict']);nf.models[0].eval()
 first_hash=getattr(nf.models[0],'first_batch_hash',None);q_update=float(nf.models[0].Q.detach().abs().max()) if a.cycle else None
 forecast=nf.predict_insample(step_size=1);v=forecast[(forecast['cutoff']>=dates.iloc[tr-1]) & (forecast['cutoff']<=dates.iloc[end-24-1])];assert len(v)==info['val_windows']*24,(len(v),info['val_windows'])
 cutoffs=pd.to_datetime(v['cutoff']);ts=pd.to_datetime(v['ds']);counts=v.groupby('cutoff').size();assert len(counts)==info['val_windows'] and (counts==24).all();assert cutoffs.min()==dates.iloc[tr-1] and cutoffs.max()==dates.iloc[end-25] and ts.min()==dates.iloc[tr] and ts.max()==dates.iloc[end-1];diff=v['NBEATSxWeekly'].to_numpy()-v['y'].to_numpy();out={'dataset':a.dataset,'method':a.method,'cycle':a.cycle,'smoke':a.smoke,'backbone_hash':backbone_hash,'first_batch_hash':first_hash,'q_absmax':q_update,'procedure':'native_neuralforecast','seed':a.seed,'val_mse':float(np.mean(diff**2)),'val_mae':float(np.mean(np.abs(diff))),'val_windows':info['val_windows'],'first_cutoff':str(cutoffs.min()),'last_cutoff':str(cutoffs.max()),'first_target':str(ts.min()),'last_target':str(ts.max()),'scaler_mean':sc.mean_.tolist(),'scaler_scale':sc.scale_.tolist(),'best_checkpoint':cb.best_model_path,'best_val_loss':float(cb.best_model_score),'runtime_seconds':time.time()-started,'peak_allocated_mib':torch.cuda.max_memory_allocated()/1048576,'test_access':'none','note':'native trainer MAE training loss, MSE validation selection; scaler identity after train-only standardization'}
 path=ROOT/'results'/f'weekly_{a.dataset}_{a.seed}_{int(a.cycle)}_{"smoke" if a.smoke else "full"}.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2),encoding='utf8');os.replace(tmp,path);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
