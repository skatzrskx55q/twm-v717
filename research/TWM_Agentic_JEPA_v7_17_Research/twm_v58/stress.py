"""Unseen conjunction-length and higher-arity tests. Evaluation-only teacher."""
from dataclasses import replace
import json,random
from pathlib import Path
from twm.schema import Atom,World
from .train import permutation_world
from .evaluate import load_models,evaluate_family


def six_conditions(seed):
    w,a=permutation_world(seed,keys=8,doors=9,edges=2)
    rng=random.Random(seed ^ 95524)
    rule=w.rules[a.name]
    actor=a.args[0]
    links=[f for f in w.facts if f.pred==rule.conditions[1].pred]
    held=[f.args[1] for f in w.facts if f.pred==rule.conditions[0].pred]
    targets=[f.args[1] for f in w.facts if f.pred==rule.conditions[2].pred]
    # Three new independent filters, all relevant to the action's effects.
    extra=(Atom('opaque_filter_a_'+str(seed),('person','held')),
           Atom('opaque_filter_b_'+str(seed),('target',)),
           Atom('opaque_filter_c_'+str(seed),('held','target','held','target')))
    facts=set(w.facts)
    for k in held:
        if rng.random()<.7:facts.add(Atom(extra[0].pred,(actor,k)))
    for d in targets:
        if rng.random()<.7:facts.add(Atom(extra[1].pred,(d,)))
    for link in links:
        if rng.random()<.7:
            k,d=link.args
            facts.add(Atom(extra[2].pred,(k,d,k,d)))
    return World(w.entities,frozenset(facts),{a.name:replace(rule,conditions=rule.conditions+extra)}),a


def run(count=25):
    result={'note':'six-condition conjunction never in v5.8 supervised pool','runs':{}}
    for i in range(3):
        model=load_models(11+i,60+i,7+i)
        r=evaluate_family(model,six_conditions,start=95_000_000,count=count)
        result['runs'][str(i)]={k:v for k,v in r.items() if k in
             ('worlds','exact','pair_tp','pair_fp','pair_fn','worlds_with_missed_pairs','failures')}
        print(i,r['exact'],'/',count,'tp',r['pair_tp'],'fp',r['pair_fp'],'fn',r['pair_fn'],flush=True)
    Path('results_v58/stress_ood.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    return result

if __name__=='__main__':run()
