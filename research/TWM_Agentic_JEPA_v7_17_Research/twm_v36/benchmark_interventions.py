"""External simulated-observation benchmark: more independent trials.

Only this experiment driver has access to the hidden-rule generator.
The v3.6 inference path never sees it. Samples are generated with identical
seed/rule and more newly observed trials, without overwriting earlier samples.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from .data import generate
from .model import load,load_guard,induce
from .benchmark import statistics_baseline


def benchmark(n=150,seed=368001, count=6, initial=4, extended=12):
    torch.set_num_threads(1)
    model=load('checkpoints/twm_v36_effect.pt')
    guard=load_guard('checkpoints/twm_v36_guard.pt')
    settings=json.loads(Path('checkpoints/twm_v36_effect.train.json').read_text())
    gt=json.loads(Path('checkpoints/twm_v36_guard.train.json').read_text())
    out={'n':n,'seed':seed,'true_effect_count':count,'initial_successes':initial,
         'extended_successes':extended,'results':{}}
    for mode in ('initial','extended'):
        states={'exact_effects_neural':0,'exact_rule_neural':0,
                'exact_effects_simple_baseline':0,'witnessed_true_effects':0}
        for i in range(n):
            ep=generate(seed+i*53,effect_count=count,correlated_noise=True,
                        n_success=extended,n_failure=3,force_arity=2+i%3)
            # The initial condition is a *strict subset* of the extended
            # observation set, with identical failures and controls. Changing
            # n_success in two separate generator calls would also change the
            # generator RNG trajectory and confound the comparison.
            observed=(ep.observations if mode=='extended' else
                 [o for o in ep.observations if not (o.attempted and o.succeeded)] +
                 [o for o in ep.observations if o.attempted and o.succeeded][:initial])
            res=induce(observed,model,guard,
                       threshold=settings['threshold'],guard_threshold=gt['threshold'])
            truth={('add',a) for a in ep.truth.additions}|{('remove',a) for a in ep.truth.removals}
            if res.rule:
                pred={('add',a) for a in res.rule.additions}|{('remove',a) for a in res.rule.removals}
                states['exact_effects_neural']+=pred==truth
                states['exact_rule_neural']+=(res.rule==ep.truth)
            states['exact_effects_simple_baseline']+=(statistics_baseline(observed)==truth)
            from .model import effects_evidence
            states['witnessed_true_effects']+=(truth<=set(effects_evidence(observed).templates))
        out['results'][mode]=states
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=150)
    ap.add_argument('--seed',type=int,default=368001)
    ap.add_argument('--out',default='results_v36/intervention_ablation.json')
    args=ap.parse_args();report=benchmark(args.n,args.seed)
    p=Path(args.out);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
