"""Reproducible 2-arity versus 3-arity graph transfer stress test."""
import json,random,argparse
from pathlib import Path
import torch
from .data import make_episode
from .rollout import AutonomousRollout
from .sparse import load


def evaluate(n=8,begin_seed=5000,out='results_v26/arity_ood.json'):
    torch.set_num_threads(min(2,torch.get_num_threads()))
    model=load();results=[]
    for span in ((1,4),(5,8)):
        for arity in (2,3):
            correct=0;complete=0
            for seed in range(begin_seed,begin_seed+n):
                e=make_episode(random.Random(seed),length=4,hop_range=span,
                               link_arity=arity,distractors=2)
                t=AutonomousRollout(model).run(e.initial,e.requests,
                                               on_ambiguity='continue')
                correct+=int(t.final.facts==e.truths[-1].facts)
                complete+=int(t.status=='complete')
            results.append({'relation_arity':arity,'hops':span,
                            'n':n,'exact_final':correct,'complete':complete})
    data={'n_per_category':n,'seed_range':[begin_seed,begin_seed+n-1],
          'results':results,
          'note':'These are synthetic generated relationships with a templated extra argument; not an arbitrary new formal logic.'}
    f=Path(out);f.parent.mkdir(parents=True,exist_ok=True)
    f.write_text(json.dumps(data,indent=2),encoding='utf8')
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=8)
    p.add_argument('--begin-seed',type=int,default=5000)
    p.add_argument('--out',default='results_v26/arity_ood.json')
    a=p.parse_args();print(json.dumps(evaluate(**vars(a)),indent=2))
