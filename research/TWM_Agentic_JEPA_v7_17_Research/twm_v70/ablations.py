"""Contrasting identical rules in worlds differing by one observed atomic fact."""
from dataclasses import replace
import json
from pathlib import Path
from .world import sample_world,resolve,oracle,predict_world
from .evaluate import load

def run(model, base=125000, target=30,limit=1500):
    both_correct=0;count=0;tried=0;models_changed=0
    for i in range(limit):
        w=sample_world(base+i,'novel_symbols',n=7,num_conditions=3,negated=True)
        found=None
        for x in w.entities:
            for y in w.entities:
                if x==y:continue
                if all(((a.predicate,resolve(a.left,w.actor,x,y),resolve(a.right,w.actor,x,y)) in w.facts)==a.required for a in w.rule.conditions):
                    found=(x,y);break
            if found:break
        if not found:continue
        a=w.rule.conditions[0]
        key=(a.predicate,resolve(a.left,w.actor,*found),resolve(a.right,w.actor,*found))
        facts=set(w.facts)
        if key in facts:facts.remove(key)
        else:facts.add(key)
        altered=replace(w,facts=frozenset(facts))
        truth1,truth2=oracle(w),oracle(altered)
        if truth1==truth2:continue
        pred1,pred2=predict_world(model,w),predict_world(model,altered)
        count+=1
        both_correct+=(pred1==truth1 and pred2==truth2)
        models_changed+=(pred1!=pred2)
        if count==target:break
    return {'both_correct':both_correct,'pairs':count,'predictions_differed':models_changed,'attempts':i+1,'selection':'Discriminating paired worlds; one condition fact changed; initial world otherwise identical'}

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--checkpoint',required=True);a.add_argument('--out',required=True);args=a.parse_args()
    d=run(load(args.checkpoint));Path(args.out).write_text(json.dumps(d,indent=2),encoding='utf8');print(d)
