import os,sys,json,pathlib
os.environ['PYTHONDONTWRITEBYTECODE']='1'; sys.dont_write_bytecode=True
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from types import SimpleNamespace
ROOT=pathlib.Path(__file__).resolve().parent
TX=ROOT.parent/'TimeXer'
CONFIG=json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'))
def load(d):
 if d not in CONFIG['datasets']: raise ValueError('Dataset row count not independently verified; refusing to guess boundaries: '+d)
 n=CONFIG['datasets'][d]; tr=int(n*.7); test=int(n*.2); end=n-test
 # nrows prevents the parser from consuming test records.
 df=pd.read_csv(TX/'dataset'/'EPF'/f'{d}.csv',nrows=end)
 if len(df)!=end:raise ValueError('incomplete train/validation data')
 cols=[c for c in df if c not in ('date','OT')]+['OT']; sc=StandardScaler().fit(df[cols].iloc[:tr].values); a=sc.transform(df[cols].values)
 return df,cols,sc,a,tr,end,n
def check(d):
 (ROOT/'results').mkdir(parents=True,exist_ok=True)
 df,cols,sc,a,tr,end,n=load(d)
 # Supply the official loader synthetic placeholder rows in place of inaccessible test records.
 pad=pd.concat([df, pd.concat([df.iloc[[-1]]]*(n-end),ignore_index=True)],ignore_index=True)
 sys.path.insert(0,str(TX)); from data_provider.data_loader import Dataset_Custom
 original=pd.read_csv
 def limited(*args,**kwargs): return pad.copy()
 pd.read_csv=limited
 try:
  train=Dataset_Custom(SimpleNamespace(augmentation_ratio=0),str(TX/'dataset'/'EPF'),flag='train',size=[168,48,24],features='MS',data_path=f'{d}.csv',target='OT',timeenc=1,freq='h')
  val=Dataset_Custom(SimpleNamespace(augmentation_ratio=0),str(TX/'dataset'/'EPF'),flag='val',size=[168,48,24],features='MS',data_path=f'{d}.csv',target='OT',timeenc=1,freq='h')
 finally: pd.read_csv=original
 checks={'scaler_mean':np.allclose(sc.mean_,train.scaler.mean_,rtol=0,atol=1e-12),'scaler_scale':np.allclose(sc.scale_,train.scaler.scale_,rtol=0,atol=1e-12),'train_values':np.array_equal(a[:tr],train.data_x),'val_values':np.array_equal(a[tr-168:end],val.data_x),'train_windows':len(train)==tr-168-24+1,'val_windows':len(val)==end-tr-24+1}
 if not all(checks.values()):raise AssertionError(checks)
 result={'dataset':d,'total_rows_assumed':n,'train':[0,tr],'val':[tr,end],'test':'not read','columns':cols,'means':sc.mean_.tolist(),'scales':sc.scale_.tolist(),'train_windows':len(train),'val_windows':len(val),'checks':checks,'oracle':'TimeXer Dataset_Custom, padded with synthetic test placeholders; no test values read'}
 (ROOT/'results'/f'comparability_{d}.json').write_text(json.dumps(result,indent=2),encoding='utf8');return result
if __name__=='__main__': print(json.dumps(check(sys.argv[1] if len(sys.argv)>1 else 'NP'),indent=2))
