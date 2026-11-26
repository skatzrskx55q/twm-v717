"""TWM v4.4 audit: unprobed, reserved combinations for online neural repair.

The oracle is confined to THIS BENCHMARK. During runtime, only observed
measurements are injected into AdaptiveResearcher. No heldout labels are used
in probe ranking, local fitting, or reliability scoring.
"""
from __future__ import annotations
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from twm_v42.runtime import load_base
from twm_v43.active import ActiveFalsifier, EpisodicHypotheses, neural_probabilities
from twm_v43.benchmark import make_law
from .repair import EpisodicNeuralRepair,FitConfig

FAMILIES=('xor3','xor4','majority3','majority4','conjunction')


def run(*,seed=44001,worlds_per_family=40,n=5,observed=10,reserved=5,budget=3,
        checkpoint='checkpoints/twm_v41_compositional.pt', config=None):
    torch.set_num_threads(1)
    rng=np.random.default_rng(seed)
    model=load_base(checkpoint)
    terms=np.array(list(product((-1,1),repeat=n)),dtype=np.float32)
    if observed+reserved+budget>len(terms):raise ValueError('More data required than factor grid contains')
    config=config or FitConfig()
    summary={}
    for family in FAMILIES:
        stats={k:0 for k in ('worlds','queries','frozen_before','frozen_after',
           'neural_before','neural_after','kernel_after','full_world_frozen_after',
           'full_world_neural_after','full_world_kernel_after','probes_measured',
           'counterexamples')}
        for i in range(worlds_per_family):
            law=make_law(family,n,rng)
            perm=rng.permutation(len(terms))
            x=terms[perm[:observed]]; holdout=terms[perm[observed:observed+reserved]]
            eligible=terms[perm[observed+reserved:]]
            y=np.array([law(row) for row in x],dtype=np.float32)
            truth=np.array([law(row)==1 for row in holdout],dtype=np.bool_)
            frozen_before=neural_probabilities(model,x,y,holdout)
            local=EpisodicNeuralRepair(x,y,config)
            neural_before=local.probabilities(holdout)
            planner=ActiveFalsifier(model,x,y,seed=seed+10003*i,allowed_probes=eligible)
            for j in range(budget):
                probe=planner.choose('active')
                if probe is None:break
                # True law evaluated ONLY after planner picks an experiment.
                report=planner.observe(probe,law(probe.conditions))
                local.observe(probe.conditions,report['measured_outcome'])
                stats['counterexamples']+=int(report['model_falsified'])
                stats['probes_measured']+=1
            frozen_after=neural_probabilities(model,planner.x,planner.y,holdout)
            neural_after=local.probabilities(holdout)
            kernel_after=EpisodicHypotheses(planner.x,planner.y).predict(holdout)[0]
            def scores(p):
                t=(np.asarray(p)>=.5)==truth
                return int(t.sum()),int(t.all())
            fb,_=scores(frozen_before);nb,_=scores(neural_before)
            fa,fa_full=scores(frozen_after);na,na_full=scores(neural_after)
            ka,ka_full=scores(kernel_after)
            stats['worlds']+=1;stats['queries']+=reserved
            for k,v in (('frozen_before',fb),('frozen_after',fa),('neural_before',nb),
              ('neural_after',na),('kernel_after',ka),('full_world_frozen_after',fa_full),
              ('full_world_neural_after',na_full),('full_world_kernel_after',ka_full)):
                stats[k]+=v
        summary[family]=stats
    total={k:sum(row[k] for row in summary.values()) for k in next(iter(summary.values()))}
    return {'title':'v4.4 on-episode training, strict heldout outcomes','seed':seed,
           'worlds_per_family':worlds_per_family,'n_factors':n,
           'initial_observations':observed,'reserved_never_probed':reserved,
           'max_new_experiments':budget,'fit':vars(config),
           'caution':'Restricted 2..8 binary-factor synthetic tasks, not general graph world modelling. Local gradient updates do not prove meta-causal understanding.',
           'families':summary,'total':total}


def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=44001)
    p.add_argument('--worlds',type=int,default=40)
    p.add_argument('--out',default='experiments/v44/evaluation.json')
    args=p.parse_args()
    report=run(seed=args.seed,worlds_per_family=args.worlds)
    out=Path(args.out);out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    for f,row in report['families'].items():
        print(f, 'frozen',row['frozen_after'],'adapter',row['neural_after'],
              'fixed_kernel',row['kernel_after'],'/',row['queries'])

if __name__=='__main__':main()
