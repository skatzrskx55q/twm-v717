"""Independent held-out audit for v5.9. References imported ONLY here.

Reports recall over actual full-rule matches by evaluating a reference oracle
on all bindings (evaluation only); runtime never imports these functions.
"""
import json
import statistics
from itertools import product
from pathlib import Path
from time import perf_counter
import torch
from twm.schema import World, Atom
from twm_v56.pair_teacher import reference_next_pair
from twm_v54.teacher import reference_next
from twm_v56.pair_world import PairRule
from twm_v56.pair_scenarios import cyclic_story
from twm_v57.sparse_inference import predict_mixed
from twm_v58.evaluate import load_models,tests
from twm_v58.train import permutation_world,true_pair_labels
from twm_v58.pair_verifier import predict_verified
from .edge_retrieval import predict_sparse_edges,select_sparse_pairs,UnsupportedSparseBinding


def evaluate_worlds(models,generator,start,count):
    transition,_,verifier=models
    info={'worlds':count,'exact_states':0,'changed_worlds':0,'changed_exact':0,
          'true_pairs':0,'pair_tp':0,'pair_fp':0,'pair_fn':0,'worlds_missed':0,
          'screened_pairs':0,'retained_pairs':0,'sum_entity_squared':0,
          'fallbacks':0,'errors':[],'sample_failures':[]}
    for i in range(count):
        world,action=generator(start+i)
        try:
            pred,meta=predict_sparse_edges(transition,verifier,world,action)
        except Exception as ex:
            info['errors'].append({'seed':start+i,'kind':type(ex).__name__,'reason':str(ex)})
            continue
        gold=reference_next_pair(world,action)
        correct=pred.facts==gold.facts
        change=gold.facts!=world.facts
        info['exact_states']+=int(correct)
        info['changed_worlds']+=int(change)
        info['changed_exact']+=int(change and correct)
        info['screened_pairs']+=meta['screened_pairs']
        info['retained_pairs']+=meta['retained_pairs']
        info['sum_entity_squared']+=meta['entity_square_baseline']
        info['fallbacks']+=int(meta['fallback_used'])
        # Evaluation-only exhaustive truth; no teacher in inference.
        es=tuple(sorted(world.entities))
        all_pairs=tuple(product(es,repeat=2))
        labels=true_pair_labels(world,action,all_pairs)
        truth={p for p,y in zip(all_pairs,labels) if y>0}
        selected,_=select_sparse_pairs(verifier,world,action)
        picked=set(selected)
        info['true_pairs']+=len(truth)
        info['pair_tp']+=len(truth & picked)
        info['pair_fp']+=len(picked-truth)
        info['pair_fn']+=len(truth-picked)
        info['worlds_missed']+=int(bool(truth-picked))
        if not correct and len(info['sample_failures'])<4:
            info['sample_failures'].append({'seed':start+i,
                 'missing':list(map(str,sorted(gold.facts-pred.facts)))[:5],
                 'extra':list(map(str,sorted(pred.facts-gold.facts)))[:5]})
    return info


def autonomous_story(models,cycles=45):
    t,r,v=models
    current,actions=cyclic_story(cycles=cycles)
    gold=current
    ok=0;changed=0;first_failure=None
    for idx,a in enumerate(actions):
        if isinstance(current.rules[a.name],PairRule):
            updated,meta=predict_sparse_edges(t,v,current,a)
        else:
            updated,meta=predict_mixed(t,r,current,a,adaptive=True)
        if isinstance(gold.rules[a.name],PairRule):
            target=reference_next_pair(gold,a)
        else:
            target=reference_next(gold,a)
        same=updated.facts==target.facts
        if not same and first_failure is None: first_failure=idx
        ok+=int(same);changed+=int(target.facts!=gold.facts)
        gold=target;current=updated
    return {'exact_steps':ok,'steps':len(actions),'true_changes':changed,
            'first_failure':first_failure}


def benchmark(models,seed=87_000_014,repetitions=7):
    t,r,v=models
    groups={
      'sparse_12':permutation_world(seed,keys=12,doors=12,edges=1),
      'moderate_12':permutation_world(seed,keys=12,doors=12,edges=6),
      'dense_12':permutation_world(seed,keys=12,doors=12,edges=12),
      'sparse_40':permutation_world(seed,keys=40,doors=40,edges=1),
    }
    results={}
    for label,(w,a) in groups.items():
        expected=reference_next_pair(w,a)
        outputs={}
        for name in ('v58','v59'):
            measures=[];last=None;failure=None
            for _ in range(repetitions):
                begin=perf_counter()
                try:
                    if name=='v58':
                        pred,meta=predict_verified(t,r,v,w,a,max_per_role=64,max_joint_pairs=10000)
                    else:
                        pred,meta=predict_sparse_edges(t,v,w,a)
                except Exception as ex:
                    failure=type(ex).__name__+': '+str(ex)
                    break
                measures.append(1000*(perf_counter()-begin));last=(pred,meta)
            item={'error':failure,'median_ms':round(statistics.median(measures),3) if measures else None}
            if last:
                pred,meta=last
                item.update({'exact':pred.facts==expected.facts,
                             'screened_pairs':meta.get('screened_pairs'),
                             'retained_pairs':meta['retained_pairs'],
                             'n_entities':len(w.entities),'n_facts':len(w.facts)})
            outputs[name]=item
        results[label]=outputs
    return results


def run(*,seeds=(11,12,13),count=12,cycles=25,benchmark_reps=5,
        start=91_000_000,path='results_v59/heldout_audit.json'):
    torch.set_num_threads(1)
    report={'version':'5.9','training_v58_seed_range':[40_000_000,41_000_044],
            'heldout_seed_start':start,'experimental_claim':'observed-fact-seeded candidate retrieval; not arbitrary rule reasoning',
            'models':{},'limitations':['Only rules with a positive joint-role relation anchor',
                   'No formal recall guarantee outside supported anchored rules',
                   'Neural pair verifier/transition inherited frozen from v5.8/v5.6',
                   'Fact storage and candidate effects remain explicit',
                   'Dense input/output may require quadratic work']}
    for s in seeds:
        models=load_models(s,60+s-11,7+s-11)
        r={'families':{}}
        for i,(name,gen) in enumerate(tests().items()):
            metrics=evaluate_worlds(models,gen,start+1000*i,count)
            r['families'][name]=metrics
            print('seed',s,name,metrics['exact_states'],'/',count,
                  'pair_fn',metrics['pair_fn'],'screened',metrics['screened_pairs'],flush=True)
        r['autonomous']=autonomous_story(models,cycles)
        if s==seeds[0] and benchmark_reps:
            r['benchmarks']=benchmark(models,repetitions=benchmark_reps)
        report['models'][str(s)]=r
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--count',type=int,default=12)
    parser.add_argument('--cycles',type=int,default=25)
    parser.add_argument('--benchmark-reps',type=int,default=5)
    args=parser.parse_args()
    run(count=args.count,cycles=args.cycles,benchmark_reps=args.benchmark_reps)
