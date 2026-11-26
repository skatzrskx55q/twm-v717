"""EVALUATION ONLY; oracle truth stored in synthetic Episode but never passed to induction.

The rule proposer/ranker is evaluated on *new* episodes and also plugged into
v3.0 neural transition for held-out predictive rollouts. Success criteria and
candidate coverage are tracked separately; coverage failure cannot be hidden.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from twm.schema import World
from twm_v30.model import predict as neural_transition,load as load_v30
from .data import generate
from .induce import load_ranker,rank_hypotheses,_candidate_key,propose


def run_group(model,predictor,seeds,**data_kw):
    totals={'n':0,'representable':0,'neural_rule_exact':0,'mdl_rule_exact':0,
            'neural_top5_contains_truth':0,'neural_transition_exact':0,
            'mdl_transition_exact':0,'predictions':0,'neural_prediction_exact':0,
            'mdl_prediction_exact':0,'mean_proposals':0}
    for seed in seeds:
        ep=generate(seed,**data_kw)
        nk=rank_hypotheses(ep.observations,model=model,top_k=5)
        mk=rank_hypotheses(ep.observations,method='mdl',top_k=1)
        truth=_candidate_key(ep.truth)
        neural= nk.ranked[0][1] if nk.ranked else None
        symbolic=mk.ranked[0][1] if mk.ranked else None
        poss={_candidate_key(c) for c in propose(ep.observations)}
        totals['n']+=1;totals['representable']+=int(truth in poss)
        totals['mean_proposals']+=nk.generated_count
        totals['neural_rule_exact']+=int(neural is not None and _candidate_key(neural)==truth)
        totals['mdl_rule_exact']+=int(symbolic is not None and _candidate_key(symbolic)==truth)
        totals['neural_top5_contains_truth']+=int(any(_candidate_key(r)==truth for _,r in nk.ranked))
        ne=me=0
        for before,action,expected,valid in ep.held_out:
            for candidate,is_nn in [(neural,True),(symbolic,False)]:
                if candidate is None:continue
                world=World(before.entities,before.facts,{candidate.action:candidate})
                got=neural_transition(predictor,world,action)
                exact=got.valid==valid and got.state.facts==expected.facts
                if is_nn:ne+=int(exact);totals['neural_prediction_exact']+=int(exact)
                else:me+=int(exact);totals['mdl_prediction_exact']+=int(exact)
            totals['predictions']+=1
        totals['neural_transition_exact']+=int(ne==len(ep.held_out))
        totals['mdl_transition_exact']+=int(me==len(ep.held_out))
    totals['mean_proposals']/=max(1,totals['n'])
    for method in ('neural','mdl'):
        totals[f'{method}_rule_accuracy']=totals[f'{method}_rule_exact']/max(1,totals['n'])
        totals[f'{method}_all_future_accuracy']=totals[f'{method}_transition_exact']/max(1,totals['n'])
    return totals


def benchmark(n=80,seed=34343,checkpoints='checkpoints',save=None):
    torch.set_num_threads(min(4,torch.get_num_threads()))
    checkpoints=Path(checkpoints)
    model=load_ranker(checkpoints/'twm_v34_ranker.pt')
    predictor=load_v30(checkpoints/'twm_v30_rules.pt')
    results={
        'in_distribution':run_group(model,predictor,[seed+i*13 for i in range(n)]),
        'ood_arity4_and_longer_guards':run_group(model,predictor,[seed+100000+i*17 for i in range(n)],challenge=True,force_arity=4),
        'confounded_ambient_events':run_group(model,predictor,[seed+200000+i*19 for i in range(n)],challenge=True,force_arity=4,correlated_noise=True),
        'unseen_three_simultaneous_effects':run_group(model,predictor,[seed+300000+i*23 for i in range(max(15,n//2))],challenge=True,force_arity=4,long_effects=True)
    }
    if save:
        path=Path(save);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps({'seed':seed,'n':n,'results':results},ensure_ascii=False,indent=2))
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=80)
    p.add_argument('--seed',type=int,default=34343)
    p.add_argument('--save',default='results_v34/benchmark.json')
    p.add_argument('--correlated-noise',action='store_true')
    args=p.parse_args()
    print(json.dumps(benchmark(n=args.n,seed=args.seed,save=args.save),ensure_ascii=False,indent=2))
