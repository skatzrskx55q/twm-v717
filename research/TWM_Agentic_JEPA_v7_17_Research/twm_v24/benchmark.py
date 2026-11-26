"""Held-out benchmarks: compare v2.3 and v2.4 on identical tasks."""
import argparse,json,random,time
from pathlib import Path
import torch
from .data import multi_hop_episode
from .train import load
from .baselines import oracle_gated_symbolic_join
from twm_v23.graph_train import load as load_v23


def evaluate(n=60,seed=100240, checkpoint='checkpoints/twm_v24_multihop.pt'):
    torch.set_num_threads(min(torch.get_num_threads(),2))
    new=load(checkpoint);old=load_v23()
    rng=random.Random(seed)
    result=[];start=time.perf_counter()
    for depth in [1,2,3,4,5,6]:
        for status in [True,False]:
            correct={k:0 for k in ['v23','v24','symbolic_upper_bound','noop']}
            valid_new=0
            for _ in range(n):
                task=multi_hop_episode(rng,split='heldout',hops=depth,
                     distractors=rng.randint(2,4),valid=status)
                v23=old.predict(task.demonstration,task.target,task.action)[0]
                v24,judgement,_=new.predict(task.demonstration,task.target,task.action)
                valid_new+=int(judgement==status)
                trials={'v23':v23,'v24':v24,
                        'symbolic_upper_bound':oracle_gated_symbolic_join(task),
                        'noop':task.target}
                for name,world in trials.items():correct[name]+=int(world.facts==task.truth.facts)
            row={'depth':depth,'valid':status,'n':n,'exact_counts':correct,
                 'fractions':{k:v/n for k,v in correct.items()},
                 'v24_validity_correct':valid_new}
            result.append(row);print(depth,status,correct,flush=True)
    return {'seed':seed,'n_per_group':n,'rows':result,
            'runtime_seconds':round(time.perf_counter()-start,2),
            'notes':['The v2.4 model was trained on paths 1-4; 5-6 are longer than training.',
                     'All strings are fresh across training and held-out tasks; same synthetic grammar.',
                     'Symbolic comparator uses ground-truth validity; this is an upper-bound baseline, not neural inference.',
                     'The model uses explicit predicate/edge-position equality in its graph matrices.',
                     'Output effect predicate is copied from the demonstration; no arbitrary unseen physical law discovery.']}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=60)
    p.add_argument('--seed',type=int,default=100240)
    p.add_argument('--checkpoint',default='checkpoints/twm_v24_multihop.pt')
    p.add_argument('--json',default='results_v24/benchmark.json')
    a=p.parse_args();r=evaluate(a.n,a.seed,a.checkpoint)
    path=Path(a.json);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()
