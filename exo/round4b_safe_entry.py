"""Round 4b isolated smoke entry; original model and training source remain unchanged."""
import os,sys,pathlib
from torch.utils.data import DataLoader
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'TimeXer'),str(ROOT/'exo')]
from round4b_safe_data import SafeEPFDataset

def safe_provider(args,flag):
 if flag not in ('train','val'):raise ValueError('test split forbidden')
 dataset=SafeEPFDataset(args,args.root_path,flag=flag,size=[args.seq_len,args.label_len,args.pred_len],features=args.features,data_path=args.data_path,target=args.target,timeenc=0 if args.embed!='timeF' else 1,freq=args.freq,seasonal_patterns=args.seasonal_patterns,total_rows=52416)
 print('SAFE_BOUNDARIES',dataset.boundary,flush=True)
 return dataset,DataLoader(dataset,batch_size=args.batch_size,shuffle=True,num_workers=args.num_workers,drop_last=False)

def main():
 argv=sys.argv[1:]
 def value(k):
  if argv.count(k)!=1:raise ValueError('exactly one '+k+' required')
  return argv[argv.index(k)+1]
 if value('--module') not in ('none','A'):raise ValueError('only baseline and A allowed')
 if value('--epochs')!='1':raise ValueError('preflight entry permits only one epoch')
 if any(k in argv for k in ('--out','--save_preds','--test_save','--qabs','--suffix')):raise ValueError('output override, test or experimental variants forbidden')
 out=ROOT/'results/round4b_preflight';out.mkdir(parents=True,exist_ok=True);sys.argv=[str(ROOT/'exo/run_exo.py')]+argv+['--out',str(out/'smoke.jsonl'),'--save_preds',str(out/'smoke_preds'),'--suffix','_safe4b']
 source=(ROOT/'exo/run_exo.py').read_text(encoding='utf8');old='df = pd.read_csv(args.root_path + args.data_path)';new='df = pd.read_csv(args.root_path + args.data_path, nrows=52416 - int(52416 * 0.2))';old2='n = len(df); ntr = int(n * 0.7); nte = int(n * 0.2)';new2='n = 52416; ntr = int(n * 0.7); nte = int(n * 0.2)'
 if source.count(old)!=1 or source.count(old2)!=1:raise RuntimeError('source version does not match audited patch')
 source=source.replace(old,new).replace(old2,new2);namespace={'__file__':str(ROOT/'exo/run_exo.py'),'__name__':'round4b_safe_run'};exec(compile(source,namespace['__file__'],'exec'),namespace);namespace['data_provider']=safe_provider;namespace['main']()
if __name__=='__main__':main()
