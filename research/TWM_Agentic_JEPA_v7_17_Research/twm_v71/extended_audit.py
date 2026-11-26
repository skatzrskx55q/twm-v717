"""Additional predeclared counterfactual, OOD amount and longer rollouts."""
from dataclasses import replace
import json
from pathlib import Path
from .train import load
from .world import generate_balanced, oracle, predict_case, MODES
from .evaluate import batch_cases, episode

def accuracy_pair(model, pairs):
    both=0;discriminating=0;both_disc=0
    for a,b in pairs:
        ta,ea=oracle(a);tb,eb=oracle(b)
        pa,pe=predict_case(model,a);pb,pb_event=predict_case(model,b)
        good=pa==ta and pe==ea and pb==tb and pb_event==eb
        both+=int(good)
        changed=(ta,ea)!=(tb,eb)
        discriminating+=int(changed)
        both_disc+=int(changed and good)
    return {'count':len(pairs),'both_correct':both,'discriminating_pairs':discriminating,'both_correct_discriminating':both_disc}

def extra(model,seed=91200):
    stress={}
    for amt in (4,5,6,7,8,9):
        cases=generate_balanced(seed+amt,100,'biology',n=10,amount=amt,max_clauses=4)
        stress[str(amt)]=batch_cases(model,cases)
    initial=generate_balanced(seed+101,100,'magic',n=8,max_clauses=3)
    cf_relation=[(c,replace(c,law=replace(c.law,relation_add=not c.law.relation_add))) for c in initial]
    cf_amount=[(c,replace(c,law=replace(c.law,amount=4 if c.law.amount!=4 else 1))) for c in initial]
    cf_mode=[(c,replace(c,law=replace(c.law,mode=MODES[(MODES.index(c.law.mode)+1)%3]))) for c in initial]
    rollouts=[episode(model,seed+200+i,90) for i in range(10)]
    out={'amount_stress':stress,
         'counterfactuals':{'relation_polarity':accuracy_pair(model,cf_relation),'amount_change':accuracy_pair(model,cf_amount),'mode_change':accuracy_pair(model,cf_mode)},
         'ninety_step_rollouts':{'full_success':sum(x['fully_correct'] for x in rollouts),'exact_steps':sum(x['exact_steps'] for x in rollouts),'total_steps':900,'episodes':rollouts}}
    return out

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=91200)
    args=p.parse_args()
    obj=extra(load(args.checkpoint),args.seed)
    Path(args.output).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    print('stress',[(k,v['correct']) for k,v in obj['amount_stress'].items()]);print('cf',obj['counterfactuals']);print('rollout',obj['ninety_step_rollouts']['full_success'])
