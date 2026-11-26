"""Reserved 90-step independent autonomous trajectories (no oracle state injection)."""
import argparse,json,time
from pathlib import Path
import torch
from twm_v63.evaluate import load,rollout


def run(paths,n=15,length=90,out='results_v65/long_audit.json'):
    start=time.time();torch.set_num_threads(1)
    data={'seeds':[996001,996001+n-1],'length':length,'models':{},'no_oracle_state_injection':True}
    for path in paths:
        model=load(path)
        trajectories=[rollout(model,seed=996001+i,length=length) for i in range(n)]
        entry={'full_autonomous':sum(r['steps_run']==length and r['exact_steps']==length for r in trajectories),
               'exact_steps':sum(r['exact_steps'] for r in trajectories),
               'invalid':sum(r['halted_at_step'] is not None for r in trajectories),
               'trajectories':trajectories}
        data['models'][Path(path).stem]=entry
        print(Path(path).stem,entry['full_autonomous'],'/',n,
              'exact',entry['exact_steps'],'/',n*length,
              'invalid',entry['invalid'],flush=True)
    data['elapsed_s']=round(time.time()-start,2)
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    Path(out).write_text(json.dumps(data,indent=2))
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+')
    p.add_argument('--n',type=int,default=15);p.add_argument('--length',type=int,default=90)
    a=p.parse_args();run(a.paths,a.n,a.length)
