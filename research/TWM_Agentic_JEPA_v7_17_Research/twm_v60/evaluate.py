"""Held-out evaluation; teachers imported here, NEVER by runtime.

This run uses three old/frozen v5.8/v5.6 weight pairs. Reports must not be
interpreted as training a new dynamics network. Seeds are not training seeds.
"""
import argparse
from dataclasses import replace
from itertools import product
import json
import statistics
from pathlib import Path
from time import perf_counter
import torch
from twm.schema import World
from twm_v56.pair_world import PairRule
from twm_v56.pair_teacher import reference_next_pair
from twm_v58.evaluate import load_models
from twm_v58.train import true_pair_labels,permutation_world
from twm_v58.pair_verifier import score_pairs,predict_verified
from twm_v57.sparse_inference import build_sparse_pair_query
from twm_v56.inference import predict_query
from twm_v59.edge_retrieval import seed_pairs,UnsupportedSparseBinding
from .factorized_retrieval import predict_factorized,select_factorized_pairs,factorized_seeds
from .scenarios import independent_world,counterfactual_rules


def family_report(t,v,*,family,start,count,keys=6,doors=7,noise=0):
    stats={'total':count,'exact':0,'changed':0,'changed_exact':0,
           'structural_tp':0,'structural_fn':0,'neural_tp':0,'neural_fn':0,
           'screened':0,'retained':0,'entity_square_baseline':0,
           'fallbacks':0,'v59_refusals':0,'errors':[]}
    for i in range(count):
        w,a=independent_world(start+i,keys=keys,doors=doors,
                              family=family,noise=noise)
        gold=reference_next_pair(w,a)
        try:seed_pairs(w,a)
        except UnsupportedSparseBinding:stats['v59_refusals']+=1
        raw,_=factorized_seeds(w,a)
        selected,meta=select_factorized_pairs(v,w,a)
        pred,_=predict_factorized(t,v,w,a)
        entities=tuple(sorted(w.entities))
        pool=tuple(product(entities,repeat=2))
        labels=true_pair_labels(w,a,pool)
        truth={p for p,k in zip(pool,labels) if float(k)>0.5}
        stats['structural_tp']+=len(truth.intersection(raw))
        stats['structural_fn']+=len(truth.difference(raw))
        stats['neural_tp']+=len(truth.intersection(selected))
        stats['neural_fn']+=len(truth.difference(selected))
        stats['screened']+=meta['screened_pairs']
        stats['retained']+=meta['retained_pairs']
        stats['entity_square_baseline']+=meta['entity_square_baseline']
        stats['fallbacks']+=int(meta['fallback_used'])
        ok=gold.facts==pred.facts
        stats['exact']+=int(ok)
        changed=gold.facts!=w.facts
        stats['changed']+=int(changed)
        stats['changed_exact']+=int(changed and ok)
        if not ok and len(stats['errors'])<5:
            stats['errors'].append({'seed':start+i,
                  'missing':list(map(str,sorted(gold.facts-pred.facts)))[:5],
                  'extra':list(map(str,sorted(pred.facts-gold.facts)))[:5]})
    return stats


def counterfactual_report(t,v,*,start,count):
    correct=0;both_different=0;errors=[]
    for i in range(count):
        (w,a),(alt,b)=counterfactual_rules(start+i)
        p,_=predict_factorized(t,v,w,a)
        q,_=predict_factorized(t,v,alt,b)
        gold1=reference_next_pair(w,a);gold2=reference_next_pair(alt,b)
        ok=p.facts==gold1.facts and q.facts==gold2.facts
        correct+=int(ok)
        both_different+=int(gold1.facts!=gold2.facts)
        if not ok and len(errors)<5:errors.append(start+i)
    return {'pairs':count,'both_correct':correct,'reference_different':both_different,'bad_seeds':errors}


def autonomous(t,v,*,seed=138000000,cycles=16):
    w,a=independent_world(seed,keys=4,doors=4,keep_prob=1)
    r=w.rules[a.name]
    close=replace(r,action='close',additions=r.removals,removals=r.additions)
    w=World(w.entities,w.facts,{**w.rules,'close':close})
    from twm.schema import Action
    actions=[a,Action('close',a.args)]*cycles
    gold_world=w;pred_world=w;exact=0;change=0;first_bad=None
    for i,action in enumerate(actions):
        pred_world,_=predict_factorized(t,v,pred_world,action)
        gold_next=reference_next_pair(gold_world,action)
        exact+=int(pred_world.facts==gold_next.facts)
        change+=int(gold_next.facts!=gold_world.facts)
        if pred_world.facts!=gold_next.facts and first_bad is None:first_bad=i
        gold_world=gold_next
    return {'steps':len(actions),'exact_steps':exact,'real_changes':change,'first_failure':first_bad}


def benchmark(t,r,v,*,seed=138100000,repeats=3):
    results={}
    for family,keys,doors in [('basic',6,6),('reverse',12,12)]:
        w,a=independent_world(seed,keys=keys,doors=doors,family=family,keep_prob=1)
        rstats={}
        for label in ['factorized','v58_role_product','full_square']:
            durations=[]; n_pairs=[]; exact=[]
            for i in range(repeats):
                t0=perf_counter()
                if label=='factorized':
                    out,m=predict_factorized(t,v,w,a)
                    n=m['screened_pairs']
                elif label=='v58_role_product':
                    out,m=predict_verified(t,r,v,w,a,max_per_role=32)
                    n=m['screened_pairs']
                else:
                    entities=tuple(sorted(w.entities))
                    pool=tuple(product(entities,repeat=2))
                    logits=score_pairs(v,w,a,pool)
                    chosen=[p for p,z in zip(pool,logits) if float(z)>=0.]
                    if not chosen:chosen=[pool[int(logits.argmax().item())]]
                    out,_=predict_query(t,w,build_sparse_pair_query(w,a,chosen))
                    n=len(pool)
                durations.append((perf_counter()-t0)*1000)
                n_pairs.append(n)
                exact.append(out.facts==reference_next_pair(w,a).facts)
            rstats[label]={'screened_pairs':n_pairs[-1],
                         'median_cpu_ms':round(statistics.median(durations),3),
                         'exact':all(exact)}
        results[family]=rstats
    return results


def run(*,count=10,repeats=3):
    torch.set_num_threads(1)
    record={'version':'6.0','purpose':'independent-positive-role structural seeds',
      'frozen_models':True,'models':{},
      'training_scope':'no new training, v5.8 and v5.6 frozen',
      'heldout_seed_start':138000000,
      'limitations':['does not support existential third variable',
        'does not generalize arbitrary negation or arithmetic',
        'product of independent role domains can be quadratic',
        'syntactic candidate completeness is not neural recall guarantee']}
    for s in (11,12,13):
        t,r,v=load_models(s,60+s-11,7+s-11)
        report={'families':{}}
        for family in ('basic','reverse','quad','pair_effect'):
            stats=family_report(t,v,family=family,start=138000000+(
                ('basic','reverse','quad','pair_effect').index(family))*10000,count=count)
            report['families'][family]=stats
            print('weight',s,family,stats['exact'],'/',count,
                  'fn',stats['neural_fn'],flush=True)
        report['counterfactual']=counterfactual_report(t,v,start=138500000,count=count)
        report['autonomous']=autonomous(t,v)
        if s==11:report['benchmarks']=benchmark(t,r,v,repeats=repeats)
        record['models'][str(s)]=report
        print('weight',s,'counterfactual',report['counterfactual'],'rollout',report['autonomous'],flush=True)
    out=Path('results_v60/heldout_audit.json')
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8')
    return record

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=10)
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args();run(count=args.count,repeats=args.repeats)
