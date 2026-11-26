"""Independent evaluation: true binding recall AND exact final states.
ReferenceNextPair is imported only here (evaluation), never in inference.
"""
import json
import statistics
from pathlib import Path
from time import perf_counter
from itertools import product
import torch
from twm_v56.model import FinalFactModel
from twm_v56.pair_teacher import reference_next_pair
from twm_v56.pair_scenarios import key_door_world,relational_effect_world,cyclic_story
from twm_v56.pair_eval import reversed_conditions_world
from twm_v56.pair_world import PairRule
from twm_v54.teacher import reference_next
from twm_v56.inference import predict_query
from twm_v57.retriever import propose_adaptive
from twm_v57.sparse_inference import predict_sparse,predict_mixed,build_sparse_pair_query
from twm_v57.train import extra_distractors
from .pair_verifier import PairVerifier,select_pairs,predict_verified
from .train import load_retriever,true_pair_labels,permutation_world


def load_models(pair_seed=11,transition_seed=60,retriever_seed=7):
    net=FinalFactModel()
    net.load_state_dict(torch.load(f'checkpoints/v56_seed{transition_seed}.pt',weights_only=True,map_location='cpu')['state_dict'])
    net.eval()
    retriever=load_retriever(retriever_seed)
    verifier=PairVerifier()
    verifier.load_state_dict(torch.load(f'checkpoints/v58_verifier_seed{pair_seed}.pt',weights_only=True,map_location='cpu')['state_dict'])
    verifier.eval()
    return net,retriever,verifier


def tests():
    return {
      'familiar_doors':lambda s:key_door_world(s,keys=5,doors=5),
      'relational_quad':lambda s:relational_effect_world(s,family='quad'),
      'swapped_effect':lambda s:relational_effect_world(s,family='swapped'),
      'reverse_conditions':lambda s:reversed_conditions_world(s),
      'permutation_sparse12':lambda s:permutation_world(s,keys=12,doors=12,edges=1),
      'permutation_6links12':lambda s:permutation_world(s,keys=12,doors=12,edges=6),
      'permutation_all12':lambda s:permutation_world(s,keys=12,doors=12,edges=12),
      'no_valid_edges':lambda s:permutation_world(s,keys=12,doors=12,edges=0),
      'wide_20x20':lambda s:permutation_world(s,keys=20,doors=20,edges=1),
      'distractors_87':lambda s:(lambda w,a:(extra_distractors(w,s,80),a))(*key_door_world(s)),
    }


def evaluate_family(models,generator,*,start,count,include_baseline=False):
    transition,retriever,verifier=models
    report={'worlds':count,'exact':0,'changes':0,'changed_exact':0,'noops':0,
            'worlds_with_missed_pairs':0,'pair_tp':0,'pair_fp':0,'pair_fn':0,
            'candidate_screened':0,'candidate_retained':0,'true_bindings':0,
            'failures':[],'prediction_errors':[]}
    if include_baseline:report.update({'baseline_exact':0,'baseline_candidates':0})
    for i in range(count):
        w,a=generator(start+i)
        gold=reference_next_pair(w,a)
        try:
            selected,info=select_pairs(verifier,retriever,w,a,max_per_role=32)
            query=build_sparse_pair_query(w,a,selected)
            pred,meta=predict_query(transition,w,query)
        except Exception as exc:
            report['prediction_errors'].append({'index':i,'kind':type(exc).__name__,'error':str(exc)})
            continue
        # A single vectorized oracle-labelled audit; never passed to runtime.
        entities=tuple(sorted(w.entities))
        all_pairs=tuple(product(entities,repeat=2))
        labels=true_pair_labels(w,a,all_pairs)
        truth={pair for pair,label in zip(all_pairs,labels) if float(label)>0.5}
        proposed=set(selected)
        report['pair_tp']+=len(truth&proposed)
        report['pair_fp']+=len(proposed-truth)
        report['pair_fn']+=len(truth-proposed)
        report['true_bindings']+=len(truth)
        report['candidate_screened']+=info['screened_pairs']
        report['candidate_retained']+=len(selected)
        report['worlds_with_missed_pairs']+=int(bool(truth-proposed))
        good=pred.facts==gold.facts
        report['exact']+=int(good)
        change=gold.facts!=w.facts
        report['changes']+=int(change)
        report['changed_exact']+=int(good and change)
        report['noops']+=int(not change)
        if not good and len(report['failures'])<4:
            report['failures'].append({'seed':start+i,'missed_facts':list(map(str,sorted(gold.facts-pred.facts)))[:6],
                                       'extra_facts':list(map(str,sorted(pred.facts-gold.facts)))[:6]})
        if include_baseline:
            try:
                old,oldmeta=predict_sparse(transition,retriever,w,a,adaptive=True,max_per_role=32)
                report['baseline_exact']+=int(old.facts==gold.facts)
                report['baseline_candidates']+=oldmeta['proposed_bindings']
            except Exception as exc:report.setdefault('baseline_errors',[]).append(str(exc))
    return report


def test_story(models,cycles=6):
    t,r,v=models
    predicted,actions=cyclic_story(cycles=cycles)
    gold_world=predicted
    exact=0;changed=0;first_fail=None
    for j,a in enumerate(actions):
        if isinstance(predicted.rules[a.name],PairRule):
            new,metadata=predict_verified(t,r,v,predicted,a,max_per_role=32)
        else:
            new,metadata=predict_mixed(t,r,predicted,a,adaptive=True)
        # Independent GOLD trajectory is advanced separately, never injected.
        if isinstance(gold_world.rules[a.name],PairRule):
            gold=reference_next_pair(gold_world,a)
        else:
            gold=reference_next(gold_world,a)
        exact+=int(new.facts==gold.facts)
        changed+=int(gold.facts!=gold_world.facts)
        if first_fail is None and new.facts!=gold.facts:first_fail=j
        predicted=new
        gold_world=gold
    return {'exact':exact,'total':len(actions),'reference_changes':changed,'first_failure':first_fail}

def bench(models,seed=82_000_014,n=6):
    t,r,v=models
    results={}
    for label,world in [('sparse',permutation_world(seed,keys=12,doors=12,edges=1)),
                        ('moderate',permutation_world(seed,keys=12,doors=12,edges=6)),
                        ('dense',permutation_world(seed,keys=12,doors=12,edges=12)),
                        ('distractors', (lambda w,a:(extra_distractors(w,seed,80),a))(*key_door_world(seed)))]:
        w,a=world
        stats={}
        for method in ('baseline','v58'):
            durations=[];candidate_counts=[]
            for _ in range(n):
                ts=perf_counter()
                if method=='baseline':pred,info=predict_sparse(t,r,w,a,adaptive=True,max_per_role=32)
                else:pred,info=predict_verified(t,r,v,w,a,max_per_role=32)
                durations.append(1000*(perf_counter()-ts))
                candidate_counts.append(info.get('proposed_bindings',info.get('retained_pairs')))
            stats[method]={'median_ms':round(statistics.median(durations),3),
                  'candidate_pairs':candidate_counts[-1],
                  'exact':pred.facts==reference_next_pair(w,a).facts}
        results[label]=stats
    return results


def run(pair_seeds=(11,12,13),count=12):
    torch.set_num_threads(1)
    result={'version':'5.8','heldout_seed_start':82_000_000,
          'training_seed_start':40_000_000,'claim':'candidate reduction only, no universal completeness guarantee',
          'models':{}}
    for s in pair_seeds:
        models=load_models(s,60+(s-11),7+(s-11))
        r={'families':{}}
        for k,(name,gen) in enumerate(tests().items()):
            stats=evaluate_family(models,gen,start=82_000_000+1000*k,count=count,include_baseline=False)
            r['families'][name]=stats
            print('seed',s,name,stats['exact'],'/',count,'pairs',stats['candidate_retained'],'/',stats['candidate_screened'],
                  'false_neg',stats['pair_fn'],flush=True)
        r['autonomous']=test_story(models,cycles=12)
        if s==11:r['benchmarks']=bench(models)
        result['models'][str(s)]=r
    Path('results_v58/heldout_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=12)
    args=p.parse_args();run(count=args.count)
