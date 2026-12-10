"""Print or execute one primary configuration using the preserved training entry."""
from pathlib import Path
import argparse,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
def command(row):
    if row['model']=='NBEATSx':
        cmd=[sys.executable,'native/weekly_run.py','--method','NBEATSx','--dataset',row['market'],'--seed',str(row['seed'])]
        if row['variant']=='A168': cmd.append('--cycle')
        return cmd
    return [sys.executable,'exo/run_exo.py','--model',row['model'],'--data',row['market'],
            '--module','A' if row['variant']=='A168' else 'none','--W','168','--seed',str(row['seed'])]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True,choices=['TimeXer','iTransformer','PatchTST','DLinear','CrossLinear','NBEATSx'])
    p.add_argument('--market',required=True,choices=['NP','PJM','BE','FR','DE'])
    p.add_argument('--variant',required=True,choices=['baseline','A168'])
    p.add_argument('--seed',type=int,choices=range(2024,2029),required=True)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args(); row=dict(model=a.model,market=a.market,variant=a.variant,seed=a.seed)
    cmd=command(row)
    print(json.dumps(cmd))
    if a.execute:
        env=dict(os.environ,PYTHONHASHSEED='2024')
        subprocess.run(cmd,cwd=ROOT,env=env,check=True)
if __name__=='__main__': main()
