"""Offline evaluation ONLY: here the law is permitted to supply experiment outcomes.

The simulation callback is passed into `ActiveFalsifier.observe` from the
benchmark; neither the planner nor runtime has access to it. Reports exactly
which base predictions were contradicted. Success is not recovery of laws.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
from twm_v42.runtime import load_base
from .active import ActiveFalsifier,enumerate_unseen,neural_probabilities


def make_law(kind,n,rng):
    idx=rng.choice(n,size=min(4,n),replace=False)
    signs=rng.integers(0,2,size=len(idx))
    def f(x):
        v=np.asarray(x)>0
        z=(v[idx]==signs).astype(int)
        if kind=='xor3':return 1 if int(z[:3].sum())%2 else -1
        if kind=='xor4':return 1 if int(z[:4].sum())%2 else -1
        if kind=='majority3':return 1 if int(z[:3].sum())>=2 else -1
        if kind=='majority4':return 1 if int(z[:4].sum())>=3 else -1
        if kind=='conjunction':return 1 if bool(z[:3].all()) else -1
        raise ValueError(kind)
    return f


def evaluate(model,kind='xor3',seed=43001,worlds=60,n=5,observed=10,budget=3,holdout=5):
    rng=np.random.default_rng(seed)
    aggregate={key:{'detected_worlds':0,'probes':0,'errors_seen':0,
                    'first_probe_detected':0,'heldout_errors_before':0,
                    'heldout_errors_after':0,'heldout_n':0}
               for key in ('active','random','uncertainty')}
    witnessable=0
    for world in range(worlds):
        law=make_law(kind,n,rng)
        all_x=np.array(list(__import__('itertools').product((-1,1),repeat=n)),dtype=np.float32)
        perm=rng.permutation(len(all_x))
        obs=all_x[perm[:observed]]
        reserved=all_x[perm[observed:observed+holdout]]
        y=np.array([law(row) for row in obs],dtype=np.float32)
        r_y=np.array([law(row) for row in reserved])
        eligible=all_x[perm[observed+holdout:]]
        initial_p=neural_probabilities(model,obs,y,reserved)
        initial_errors=int(np.count_nonzero((initial_p>=.5)!=(r_y==1)))
        nn=neural_probabilities(model,obs,y,eligible)
        # Oracle used ONLY by the offline benchmark, not the proposal module.
        can_falsify=any((p>=.5)!=(law(x)==1) for p,x in zip(nn,eligible))
        witnessable+=int(can_falsify)
        for mode in aggregate:
            planner=ActiveFalsifier(model,obs,y,seed=seed+world*37+11,allowed_probes=eligible)
            detected=False
            for t in range(budget):
                probe=planner.choose(mode)
                if probe is None:break
                measured=law(probe.conditions)
                record=planner.observe(probe,measured)
                aggregate[mode]['probes']+=1
                if record['model_falsified']:
                    aggregate[mode]['errors_seen']+=1
                    if t==0:aggregate[mode]['first_probe_detected']+=1
                    detected=True
            if detected:aggregate[mode]['detected_worlds']+=1
            updated_p=neural_probabilities(model,planner.x,planner.y,reserved)
            aggregate[mode]['heldout_errors_before']+=initial_errors
            aggregate[mode]['heldout_errors_after']+=int(np.count_nonzero((updated_p>=.5)!=(r_y==1)))
            aggregate[mode]['heldout_n']+=len(reserved)
    return {'family':kind,'seed':seed,'worlds':worlds,'falsifiable_at_start':witnessable,
            'conditions':n,'initial_observations':observed,'reserved_heldout_per_world':holdout,
            'max_experiments':budget,'strategies':aggregate,
            'metric':'counterexample discovery plus neural forecast errors on untouched, NEVER probed heldout combinations; not recovery of the complete law'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=43001)
    p.add_argument('--worlds',type=int,default=60)
    p.add_argument('--budget',type=int,default=3)
    p.add_argument('--out',default='experiments/v43/evaluation.json')
    a=p.parse_args()
    torch.set_num_threads(1)
    model=load_base('checkpoints/twm_v41_compositional.pt')
    result=[evaluate(model,k,a.seed+i*1000,a.worlds,5,10,a.budget) for i,k in enumerate(('xor3','xor4','majority3','majority4','conjunction'))]
    out=Path(a.out);out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    for row in result:print(row['family'],row['falsifiable_at_start'],{k:(v['detected_worlds'],v['heldout_errors_before'],v['heldout_errors_after']) for k,v in row['strategies'].items()})
if __name__=='__main__':main()
