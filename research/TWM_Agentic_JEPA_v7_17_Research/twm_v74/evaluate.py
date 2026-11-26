"""Benchmarks use the unchanged v7.3 oracle-separated evaluator."""
import argparse,json
from pathlib import Path
from twm_v73.evaluate import run
from .train import load

def evaluate(checkpoint,seed=974000,n_per_group=45,episodes=4):
    return run(load(checkpoint),seed=seed,n_per_group=n_per_group,episodes=episodes)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--seed',type=int,default=974000)
    p.add_argument('--group-size',type=int,default=45);p.add_argument('--episodes',type=int,default=4)
    p.add_argument('--out',required=True);a=p.parse_args()
    res=evaluate(a.checkpoint,a.seed,a.group_size,a.episodes)
    Path(a.out).write_text(json.dumps(res,indent=2,ensure_ascii=False))
    print(json.dumps({'checkpoint':a.checkpoint,'groups':{k:v['exact_state_event'] for k,v in res['groups'].items()},'histories':{k:v['fully_correct'] for k,v in res['histories'].items()}},ensure_ascii=False))
