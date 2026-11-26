"""Own-state multistep rollouts; no teacher-forcing of intermediate states."""
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from .world import DOMAINS,Atom,Rule,World,sample_world,resolve,oracle,predict_world
from .evaluate import load

def run(model,base_seed=111000,episodes=16,horizon=35):
    valid=0;first_mismatch=[];correct_steps=0;total=episodes*horizon
    real_changes=0
    for episode in range(episodes):
        rng=np.random.default_rng(base_seed+episode)
        init=sample_world(base_seed+episode,'novel_symbols',n=9,num_conditions=3,negated=True)
        predicted=init;reference=init
        first=None
        for step in range(horizon):
            # New law at each step; state for the model comes ONLY from its own forecast.
            positions=rng.choice(4,size=int(rng.integers(1,5)),replace=False)
            cond=[]
            for pos in positions:
                role=[('actor','x'),('x','y'),('actor','y'),('y','x')][int(pos)]
                pred=DOMAINS['novel_symbols'][int(pos)]
                cond.append(Atom(pred,*role,bool(rng.integers(0,2))))
            rule=Rule(tuple(cond),DOMAINS['novel_symbols'][-1],bool(rng.integers(0,2)))
            predicted=replace(predicted,rule=rule)
            reference=replace(reference,rule=rule)
            pred_next=predict_world(model,predicted)
            gold_next=oracle(reference)
            if gold_next!=reference.facts:real_changes+=1
            if pred_next==gold_next:correct_steps+=1
            elif first is None:first=step+1
            predicted=replace(predicted,facts=pred_next)
            reference=replace(reference,facts=gold_next)
        valid+=(first is None)
        first_mismatch.append(first)
    return {'complete_episodes':valid,'episodes':episodes,'horizon':horizon,'exact_states':correct_steps,'total_states':total,'oracle_changed_steps':real_changes,'first_error_step':first_mismatch,'teacher_forcing':False,'supports_only_bounded_binary_relational_rules':True}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();stats=run(load(a.checkpoint));Path(a.out).write_text(json.dumps(stats,indent=2),encoding='utf8');print(json.dumps(stats,indent=2))
