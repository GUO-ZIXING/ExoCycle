"""Round 4b validation-only Dataset_Custom: never materializes test rows."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset
from utils.timefeatures import time_features

class SafeEPFDataset(Dataset):
 def __init__(self,args,root_path,flag='train',size=None,features='MS',data_path='',target='OT',scale=True,timeenc=1,freq='h',seasonal_patterns=None,total_rows=52416):
  if flag not in ('train','val'):raise ValueError('test split forbidden')
  if not scale or features not in ('M','MS') or getattr(args,'augmentation_ratio',0)!=0:raise ValueError('unsupported unsafe configuration')
  self.seq_len,self.label_len,self.pred_len=size;self.flag=flag;self.target=target;self.total_rows=int(total_rows)
  self.train_end=int(self.total_rows*.7);self.val_end=self.total_rows-int(self.total_rows*.2)
  # The CSV parser only produces rows in [0, val_end); no test target enters an array.
  df=pd.read_csv(Path(root_path)/data_path,nrows=self.val_end)
  if len(df)!=self.val_end:raise ValueError('source shorter than declared validation boundary')
  cols=[c for c in df.columns if c not in ('date',target)]+[target]; raw=df[cols].to_numpy();self.scaler=StandardScaler().fit(raw[:self.train_end]);transformed=self.scaler.transform(raw)
  start,end=(0,self.train_end) if flag=='train' else (self.train_end-self.seq_len,self.val_end)
  self.data_x=transformed[start:end];self.data_y=self.data_x;stamp=pd.to_datetime(df.date.iloc[start:end])
  if timeenc==1:self.data_stamp=time_features(pd.to_datetime(stamp.to_numpy()),freq=freq).transpose(1,0)
  elif timeenc==0:self.data_stamp=np.column_stack([stamp.dt.month,stamp.dt.day,stamp.dt.dayofweek,stamp.dt.hour])
  else:raise ValueError('unknown time encoding')
  self.boundary={'flag':flag,'materialized_rows':[0,self.val_end],'fit_rows':[0,self.train_end],'slice_rows':[start,end],'test_start':self.val_end,'declared_total_rows':self.total_rows}
 def __len__(self):return len(self.data_x)-self.seq_len-self.pred_len+1
 def __getitem__(self,index):
  if not 0<=index<len(self):raise IndexError(index)
  x0=index;x1=x0+self.seq_len;y0=x1-self.label_len;y1=y0+self.label_len+self.pred_len
  return self.data_x[x0:x1],self.data_y[y0:y1],self.data_stamp[x0:x1],self.data_stamp[y0:y1]
 def inverse_transform(self,data):return self.scaler.inverse_transform(data)
