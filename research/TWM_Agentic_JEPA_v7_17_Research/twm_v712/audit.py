"""Matched, full-state autonomous audit with exact active-step accounting.

After the first error the episode cannot count as fully successful. We stop
neural rollout at that point but continue teacher ONLY to count the true number
of changes throughout the full scheduled horizon. Never reset the model state.
"""
import argparse,json
from pathlib import Path
import torch
from .model import load
from .evaluate import trajectory
from .schedules import TRAIN_SCHEDULES,TEST_ONLY_SCHEDULES


def run(checkpoint,seed=1800000,episodes=3,length=90,amounts=(1,2),schedules=None):
    torch.set_num_threads(1)
    m=load(checkpoint)
    if schedules is None:schedules=('standard','scrambled','crossmix',*TEST_ONLY_SCHEDULES)
    output={}
    for sched in schedules:
        rows=[];base=[]
        for amount in amounts:
            for i in range(episodes):
                s=seed+10000*amount+i*53
                rows.append(trajectory(m,s,length,amount,sched,False))
                base.append(trajectory(m,s,length,amount,sched,True))
        def stats(rows):
            return dict(episodes=len(rows),completed=sum(int(x['completed']) for x in rows),
               executed=sum(x['executed'] for x in rows),
               changed_reference_steps=sum(x['reference_changes'] for x in rows),
               change_density=round(sum(x['reference_changes'] for x in rows)/(len(rows)*length),4),
               correct_active_before_failure=sum(x['exact_change_steps'] for x in rows),
               invalid_stops=sum(int(x['invalid_stop']) for x in rows),
               opposed_steps=sum(x['opposed_steps'] for x in rows),
               first_errors=[x['first_error'] for x in rows],details=rows)
        output[sched]=dict(model=stats(rows),baseline=stats(base))
    return dict(checkpoint=checkpoint,seed=seed,horizon=length,amounts=list(amounts),
        episodes_per_amount=episodes,not_tested=len(schedules)==0,
        teacher_is_evaluation_only=True,stops_on_first_error=True,
        results=output)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True)
    p.add_argument('--seed',type=int,default=1800000);p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--length',type=int,default=90);p.add_argument('--amounts',nargs='+',type=int,default=[1,2])
    p.add_argument('--out',required=True)
    a=p.parse_args()
    results=run(a.checkpoint,a.seed,a.episodes,a.length,tuple(a.amounts))
    dest=Path(a.out);dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(results,ensure_ascii=False,indent=2))
    print(a.checkpoint,[(s,x['model']['completed'],x['baseline']['completed'],x['model']['change_density']) for s,x in results['results'].items()])
