"""NBEATSx with optional ExoCycle A168; cycle is carried outside the backbone inputs."""
import torch, hashlib
from neuralforecast.models import NBEATSx
class NBEATSxWeekly(NBEATSx):
 def __init__(self,*args,apply_cycle=False,**kwargs):
  super().__init__(*args,**kwargs);self.apply_cycle=apply_cycle
  if apply_cycle:self.Q=torch.nn.Parameter(torch.zeros(168))
 def _create_windows(self,batch,step,w_idxs=None):
  windows=super()._create_windows(batch,step,w_idxs)
  if step=='train' and not hasattr(self,'first_batch_hash'):
   a=windows['temporal'].detach().cpu().contiguous().numpy();self.first_batch_hash=hashlib.sha256(a.tobytes()).hexdigest()
  return windows
 def _parse_windows(self,batch,windows):
  result=list(super()._parse_windows(batch,windows));idx=windows['temporal_cols'].get_loc('hour_of_week');indices=windows['temporal'][:,:,idx]
  if not torch.all((indices>=0)&(indices<=167)&(indices==indices.round())):raise ValueError('invalid hour-of-week indices')
  result[5]=indices.long().unsqueeze(-1)
  return tuple(result)
 def forward(self,batch):
  x=dict(batch);idx=x.pop('futr_exog');x['futr_exog']=None
  if idx is None or idx.shape[1]!=self.input_size+self.h:raise ValueError('missing timestamp indices')
  if not self.apply_cycle:return super().forward(x)
  x['insample_y']=x['insample_y']-self.Q[idx[:,:self.input_size,0]]
  y=super().forward(x)
  cycle=self.Q[idx[:,self.input_size:,0]]
  return y+cycle.unsqueeze(-1) if y.ndim==3 else y+cycle

