"""Identifiability benchmark; simulator imported ONLY in this evaluation file.

Paired passive observations: A=C, so mechanism hypotheses ACTION / CONTEXT /
AND / OR are observationally indistinguishable. Interventions A!=C help.
Each strategy has SAME hidden worlds, same passive observations and 2-probe budget.
"""
from __future__ import annotations
import argparse,json,random,collections
from pathlib import Path
import torch
from .data import generate
from .model import (load,extract,infer,symbolic_infer,select_probe,MODES,MECHANISMS,decisions)
from twm_v34.induce import lift


def truth_keys(w):
    return { (direction,lift(atom,w.action)):MECHANISMS[j]
             for (direction,atom),j in zip(w.templates,w.mechanisms)}


def one(w,model,policy,seed,limit=2):
    rnd=random.Random(seed)
    obs=w.passive()
    chosen=[]
    for turn in range(limit):
        if policy=='neural_active':_,p=infer(obs,w.context_predicate,model)
        elif policy in ('symbolic_active','symbolic_full'):_,p=symbolic_infer(obs,w.context_predicate,noise=max(.012,w.error_rate))
        elif policy=='random':p=None
        elif policy=='repeat':p=None
        else:raise ValueError('Unknown policy')
        if policy.endswith('_active') or policy=='symbolic_full':probe,_=select_probe(p)
        elif policy=='repeat':probe=(True,True)
        else:probe=rnd.choice(MODES)
        if probe is None:break
        chosen.append(probe)
        obs.append(w.trial(*probe,replicate=3000+turn))
    if policy=='symbolic_full':
        ev,posterior=symbolic_infer(obs,w.context_predicate,noise=max(.012,w.error_rate))
    else:
        ev,posterior=infer(obs,w.context_predicate,model)
    d=decisions(ev,posterior,min_confidence=.7)
    truth=truth_keys(w)
    exact=len(d)==len(truth) and all(d.get(key,('?',))[0]==tag for key,tag in truth.items())
    # Causal effects that occur when A but NOT when context C is activated.
    true_action={k for k,v in truth.items() if v=='action'}
    predicted_action={k for k,(v,conf) in d.items() if v=='action'}
    # Evaluate neural final classification for EVERY strategy; only the probe choice differs.
    return {'exact':int(exact),'action_set_exact':int(true_action==predicted_action),
            'correct_effects':sum(d.get(k,('?',))[0]==v for k,v in truth.items()),
            'n_effects':len(truth),'abstentions':sum(v=='undetermined' for v,_ in d.values()),
            'probes':[list(x) for x in chosen]}


def evaluate(n=160,seed=370900,checkpoint='checkpoints/twm_v37_contrast.pt',
             noise=0.,limit=2):
    torch.set_num_threads(1)
    model=load(checkpoint)
    names=('neural_active','symbolic_active','symbolic_full','random','repeat')
    totals={name:collections.Counter() for name in names}
    examples=[]
    for i in range(n):
        w=generate(seed+i,n_effects=8,arity=4,error_rate=noise,balance=True)
        row={'world_seed':seed+i}
        for strategy in names:
            r=one(w,model,strategy,seed*7+i*23,limit)
            totals[strategy].update({k:v for k,v in r.items() if isinstance(v,int)})
            row[strategy]=r
        if i<8:examples.append(row)
    table={name:{'exact_effect_mechanisms':cnt['exact'],'action_set_exact':cnt['action_set_exact'],
                 'correct_effects':cnt['correct_effects'],
                 'total_effects':cnt['n_effects'],
                 'abstentions':cnt['abstentions'],
                 'worlds':n,'probe_budget':limit}
          for name,cnt in totals.items()}
    return {'benchmark':'TWM v3.7 confounded intervention design',
            'seed':seed,'n_worlds':n,'error_rate':noise,
            'ood_arities':4,'mechanism_catalog':list(MECHANISMS),
            'all_strategies_except_symbolic_full_use_identical_frozen_neural_classifier':True,
            'passive_design':'Only A=C, so four mechanisms are observationally indistinguishable',
            'results':table,'sample_trials':examples}


def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=160)
    p.add_argument('--seed',type=int,default=370900)
    p.add_argument('--noise',type=float,default=0.)
    p.add_argument('--out',default='results_v37/benchmark_a.json')
    p.add_argument('--checkpoint',default='checkpoints/twm_v37_contrast.pt')
    args=p.parse_args()
    results=evaluate(args.n,args.seed,args.checkpoint,args.noise)
    f=Path(args.out);f.parent.mkdir(parents=True,exist_ok=True)
    f.write_text(json.dumps(results,indent=2,ensure_ascii=False))
    print(json.dumps(results['results'],indent=2))
if __name__=='__main__':main()
