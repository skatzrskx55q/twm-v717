"""Offline stress tests, including a function OUTSIDE the degree-4 repair basis.

No generator/import here is invoked from the runtime learner.
"""
from __future__ import annotations
import json,argparse
from itertools import product
from pathlib import Path
import numpy as np
from .repair import EpisodicNeuralRepair, FitConfig


def evaluate(*, seed=44910, worlds=40, n=6, mode='xor5', observed=22, reserved=6, noise=0.):
    rng=np.random.default_rng(seed)
    allx=np.asarray(list(product((-1,1),repeat=n)),np.float32)
    assert observed+reserved<=len(allx) and n>=5
    correct=0;world_exact=0;seen=0
    for _ in range(worlds):
        chosen=rng.choice(n,size=5,replace=False)
        signs=rng.choice([-1,1],size=5)
        def actual(x):
            matches=(x[chosen]==signs).astype(int)
            if mode=='xor5':return 1 if matches.sum()%2 else -1
            if mode=='majority5':return 1 if matches.sum()>=3 else -1
            if mode=='and5':return 1 if matches.sum()==5 else -1
            raise ValueError('Bad mode')
        perm=rng.permutation(len(allx))
        x=allx[perm[:observed]];q=allx[perm[observed:observed+reserved]]
        y=np.asarray([actual(row) for row in x],np.float32)
        if noise:
            mask=rng.random(len(y))<noise
            y[mask]*=-1
        truth=np.asarray([actual(row)==1 for row in q],np.bool_)
        local=EpisodicNeuralRepair(x,y,FitConfig())
        predicted=local.probabilities(q)>=.5
        correct+=int((predicted==truth).sum())
        world_exact+=int(np.all(predicted==truth))
        seen+=len(q)
    return {'seed':seed,'worlds':worlds,'n_factors':n,'law':mode,
            'initial_observations':observed,'reserved_never_seen':reserved,
            'training_label_flip_probability':noise,
            'heldout_correct':correct,'heldout_total':seen,
            'worlds_exact':world_exact,
            'caution':'This is a standalone synthetic law benchmark, not joint relational world modeling.'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='experiments/v44/stress.json')
    ap.add_argument('--seed',type=int,default=44910);ap.add_argument('--worlds',type=int,default=40)
    a=ap.parse_args()
    variants=[(6,'xor5',0.),(6,'majority5',0.),(6,'majority5',0.10),
              (8,'xor5',0.),(8,'majority5',0.)]
    results=[evaluate(seed=a.seed+i*113,worlds=a.worlds,n=n,mode=mode,noise=noise)
             for i,(n,mode,noise) in enumerate(variants)]
    p=Path(a.out);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(results,ensure_ascii=False,indent=2))
    for r in results:print(r['n_factors'],r['law'],r['training_label_flip_probability'],
                            f"{r['heldout_correct']}/{r['heldout_total']}")
if __name__=='__main__':main()
