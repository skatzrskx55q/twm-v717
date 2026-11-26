"""Disjoint held-out audit, explicit failures, and reproducible CPU timings."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json
import random
import statistics
import torch
from twm.schema import World,Action,Atom
from twm_v56.model import FinalFactModel
from twm_v56.pair_inference import predict_pair
from twm_v56.pair_teacher import reference_next_pair
from twm_v56.pair_scenarios import key_door_world,relational_effect_world,cyclic_story
from twm_v56.pair_eval import reversed_conditions_world,changed_law_pair
from twm_v56.pair_world import PairRule
from twm_v54.teacher import reference_next
from .retriever import RoleRetriever,propose_bindings
from .sparse_inference import predict_sparse,rollout_mixed
from .train import extra_distractors,teacher_unary_labels

FAMILIES={'doors':key_door_world,
          'reversed_conditions':reversed_conditions_world,
          'pair':lambda s:relational_effect_world(s,family='pair'),
          'swapped':lambda s:relational_effect_world(s,family='swapped'),
          'quad':lambda s:relational_effect_world(s,family='quad'),
          'alias':lambda s:relational_effect_world(s,family='alias')}


def load_models(seed):
    model=FinalFactModel()
    model.load_state_dict(torch.load(f'checkpoints/v56_seed{seed}.pt',weights_only=True)['state_dict'])
    model.eval()
    retriever=RoleRetriever()
    rs=seed-53
    retriever.load_state_dict(torch.load(f'checkpoints/v57_retriever_seed{rs}.pt',weights_only=True)['state_dict'])
    retriever.eval()
    return model,retriever


def eval_worlds(model,retriever,generator,*,start,count,distractors=0,budget=6):
    exact=changed=changed_exact=no_op=noop_exact=tp=fp=fn=recall_full=0
    proposed=[];sizes=[];example_failure=None
    for i in range(count):
        seed=start+i
        w,a=generator(seed)
        if distractors:w=extra_distractors(w,seed,distractors)
        gold=reference_next_pair(w,a)
        pred,metadata=predict_sparse(model,retriever,w,a,budget=budget)
        ok=pred.facts==gold.facts
        exact+=int(ok)
        if gold.facts!=w.facts:changed+=1;changed_exact+=int(ok)
        else:no_op+=1;noop_exact+=int(ok)
        edits=w.facts^gold.facts;guess=w.facts^pred.facts
        tp+=len(edits&guess);fp+=len(guess-edits);fn+=len(edits-guess)
        proposed.append(metadata['proposed_bindings']);sizes.append(len(w.entities))
        if not ok and example_failure is None:
            example_failure={'seed':seed,'missing_edits':[str(z) for z in sorted(edits-guess)][:8],
                  'unexpected_edits':[str(z) for z in sorted(guess-edits)][:8]}
        selected,_=propose_bindings(retriever,w,a,budget=budget)
        y=teacher_unary_labels(w,a)
        labels=tuple(sorted(w.entities))
        all_roles=all(labels[j] in selected[r] for r in range(2)
                          for j in range(len(labels)) if y[r,j].item()>0.5)
        recall_full+=int(all_roles)
    return {'exact':exact,'count':count,'changes':changed,'changed_exact':changed_exact,
          'no_ops':no_op,'noop_exact':noop_exact,'tp':tp,'fp':fp,'fn':fn,
          'all_partial_role_targets_recalled':recall_full,
          'mean_proposed_bindings':statistics.mean(proposed),
          'mean_entities':statistics.mean(sizes),'first_failure':example_failure}


def law_flips(model,retriever,*,start,count,budget=6):
    exact=discriminating=0
    for i in range(count):
        (w,a),(v,b)=changed_law_pair(start+i)
        gw=reference_next_pair(w,a);gv=reference_next_pair(v,b)
        if gw.facts==gv.facts:continue
        pw,_=predict_sparse(model,retriever,w,a,budget=budget)
        pv,_=predict_sparse(model,retriever,v,b,budget=budget)
        discriminating+=1
        exact+=int(pw.facts==gw.facts and pv.facts==gv.facts)
    return {'both_exact':exact,'discriminating_pairs':discriminating}


def story(model,retriever):
    w,acts=cyclic_story(cycles=8)
    predicted=rollout_mixed(model,retriever,w,acts)
    exact=nontrivial=0
    for act,p in zip(acts,predicted):
        gold=reference_next_pair(w,act) if isinstance(w.rules[act.name],PairRule) else reference_next(w,act)
        nontrivial+=int(gold.facts!=w.facts)
        exact+=int(p.facts==gold.facts)
        w=gold
    return {'exact':exact,'total':len(acts),'true_changes':nontrivial,
            'fully_correct':exact==len(acts)}


def benchmarks(model,retriever,*,seed=113_000_005):
    cases=[('11_entities',key_door_world(seed,keys=5,doors=5)),
           ('11_entities_quad',relational_effect_world(seed,family='quad'))]
    times={}
    for label,(w,a) in cases:
        for mode in ('full','sparse'):
            durations=[];metadata=None
            for _ in range(8):
                start=perf_counter()
                if mode=='full':
                    p,metadata=predict_pair(model,w,a)
                else:
                    p,metadata=predict_sparse(model,retriever,w,a,budget=6)
                durations.append(perf_counter()-start)
            times[label+'_'+mode]={'median_ms':round(1000*statistics.median(durations),3),
                     'world_entities':len(w.entities),'predicted_exact':p.facts==reference_next_pair(w,a).facts,
                     'binding_count':len(w.entities)**2 if mode=='full' else metadata['proposed_bindings'],
                     'candidate_rows':metadata['pair_count']}
    for n in (11,31,51,101):
        w,a=key_door_world(seed+13)
        w=extra_distractors(w,seed+13,n-len(w.entities))
        durations=[]
        for _ in range(6):
            t=perf_counter();p,meta=predict_sparse(model,retriever,w,a,budget=6)
            durations.append(perf_counter()-t)
        times[f'sparse_{n}_entities']={'median_ms':round(1000*statistics.median(durations),3),
                 'binding_count':meta['proposed_bindings'],'candidate_rows':meta['pair_count'],
                 'predicted_exact':p.facts==reference_next_pair(w,a).facts}
    return times


def audit(*,models=(60,61,62),count=30):
    torch.set_num_threads(1)
    report={'version':'v5.7','heldout_seed_start':111_000_000,
            'training_seed_range':'1000000..1000279, separate pretraining on synthetic matching',
            'retrieval_budget':6,'runs':{}}
    for seed in models:
        model,retriever=load_models(seed)
        stats={'families':{}}
        for i,(name,generator) in enumerate(FAMILIES.items()):
            stats['families'][name]=eval_worlds(model,retriever,generator,
                     start=111_000_000+i*1000,count=count)
        stats['large_distractors']={}
        for i,name in enumerate(('doors','pair','quad')):
            stats['large_distractors'][name]=eval_worlds(model,retriever,FAMILIES[name],
                     start=112_000_000+i*1000,count=count,distractors=40)
        stats['law_flips']=law_flips(model,retriever,start=112_700_000,count=count)
        stats['story']=story(model,retriever)
        stats['crowded_underbudget']=eval_worlds(model,retriever,
                 lambda s:key_door_world(s,keys=12,doors=12),
                 start=113_400_000,count=count,budget=6)
        stats['crowded_budget12']=eval_worlds(model,retriever,
                 lambda s:key_door_world(s,keys=12,doors=12),
                 start=113_400_000,count=count,budget=12)
        if seed==60:stats['benchmarks']=benchmarks(model,retriever)
        report['runs'][str(seed)]=stats
        print('seed',seed,'families',{k:v['exact'] for k,v in stats['families'].items()},
              'large',{k:v['exact'] for k,v in stats['large_distractors'].items()},
              'crowded',stats['crowded_underbudget']['exact'],stats['crowded_budget12']['exact'],flush=True)
    Path('results_v57').mkdir(exist_ok=True)
    Path('results_v57/heldout_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--count',type=int,default=30)
    args=parser.parse_args()
    audit(count=args.count)
