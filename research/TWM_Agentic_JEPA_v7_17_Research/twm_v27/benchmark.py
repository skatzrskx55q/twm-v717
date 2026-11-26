"""Independent-seed evaluation; keeps genuine failure cases and baselines."""
from __future__ import annotations
import argparse,json,random,statistics
from pathlib import Path
from .data import make_trial
from .model import load,apply_selection,V27Transition
from .baselines import intersection_minus_controls,majority_difference,paired_difference,paired_any_difference


def assess_one(method,trial):
    if method=='neural': raise RuntimeError('requires a model')
    if method=='intersection':chosen=intersection_minus_controls(trial.observations)
    elif method=='majority':chosen=majority_difference(trial.observations)
    elif method=='paired_difference':chosen=paired_difference(trial.observations)
    elif method=='paired_any':chosen=paired_any_difference(trial.observations)
    else:raise ValueError(method)
    pred=apply_selection(trial.target,trial.target_action,chosen)
    return {'exact':pred.facts==trial.truth.facts,'tp':len(chosen & trial.causal_patterns),
            'fp':len(chosen-trial.causal_patterns),
            'fn':len(trial.causal_patterns-chosen),'n':len(trial.causal_patterns)}


def assess_model(model,trial,obs=None,band=0):
    observations=trial.observations if obs is None else obs
    if not any(x.performed for x in observations):raise ValueError('no positive observation')
    out=model.discover(observations,ambiguity_band=band)
    chosen=frozenset(p for p,_ in out['selected'])
    pred=apply_selection(trial.target,trial.target_action,chosen)
    return {'exact':pred.facts==trial.truth.facts and not bool(out['uncertain']),
            'tp':len(chosen & trial.causal_patterns),
            'fp':len(chosen-trial.causal_patterns),
            'fn':len(trial.causal_patterns-chosen),
            'n':len(trial.causal_patterns),
            'abstain':bool(out['uncertain']),
            'unseen_templates':len(trial.causal_patterns - set(p for p,_ in out['all']))}


def summarise(rows):
    n=len(rows);tp=sum(r['tp'] for r in rows);fp=sum(r['fp'] for r in rows)
    fn=sum(r['fn'] for r in rows)
    return {'cases':n,'exact':sum(r['exact'] for r in rows),
            'exact_rate':round(sum(r['exact'] for r in rows)/n,4),
            'precision':round(tp/(tp+fp),4) if tp+fp else None,
            'recall':round(tp/(tp+fn),4) if tp+fn else None,
            'false_positives':fp, 'missed_effects':fn,
            'abstentions':sum(r.get('abstain',False) for r in rows),
            'unseen_templates':sum(r.get('unseen_templates',0) for r in rows)}


def evaluate(n=120,seed=27011,checkpoint='checkpoints/twm_v27_multiobs.pt',
             output=None,short=False):
    model=load(checkpoint)
    rng=random.Random(seed)
    scenarios={'standard':{'acted':5,'controls':3,'noises':6,'seen_prob':.9},
               'dense':{'acted':6,'controls':4,'noises':16,'seen_prob':.86},
               'shifted':{'acted':5,'controls':3,'noises':9,'seen_prob':.85},
               'control_copy':{'acted':5,'controls':3,'noises':8,'seen_prob':.95},
               'paired_dense':{'acted':5,'controls':5,'noises':16,'seen_prob':.85,'paired':True},
               'paired_shifted':{'acted':5,'controls':5,'noises':9,'seen_prob':.85,'paired':True},
               'paired_control_copy':{'acted':5,'controls':5,'noises':8,'seen_prob':.95,'paired':True},
               'observational':{'acted':5,'controls':0,'noises':7,'seen_prob':1}}
    if short:scenarios={k:v for k,v in scenarios.items() if k in ('standard','dense','paired_dense')}
    answer={'version':'2.7','seed':seed,'n_per_scenario':n,
            'synthetic_distributions':'opaque predicates and IDs held out by split prefix',
            'not_causal_identification':'matched controls required for interpreting effects',
            'scenarios':{}}
    for mode,config in scenarios.items():
        results={'neural':[],'intersection':[],'majority':[],'paired_difference':[],'paired_any':[],
                 'one_acted':[],'without_controls':[],'lost_pair_metadata':[]}
        for i in range(n):
            t=make_trial(rng,split=f'eval{seed}_{i}',
                difficulty=mode.removeprefix('paired_'),**config)
            results['neural'].append(assess_model(model,t))
            results['intersection'].append(assess_one('intersection',t))
            results['majority'].append(assess_one('majority',t))
            if config.get('paired'):
                results['paired_difference'].append(assess_one('paired_difference',t))
                results['paired_any'].append(assess_one('paired_any',t))
                from dataclasses import replace
                unpaired=tuple(replace(obs,group_id=None) for obs in t.observations)
                results['lost_pair_metadata'].append(assess_model(model,t,unpaired))
            if mode!='observational':
                acted=[x for x in t.observations if x.performed]
                results['one_acted'].append(assess_model(model,t,acted[:1]))
                results['without_controls'].append(assess_model(model,t,acted))
        answer['scenarios'][mode]={k:summarise(v) for k,v in results.items() if v}
    if output:
        Path(output).parent.mkdir(parents=True,exist_ok=True)
        Path(output).write_text(json.dumps(answer,ensure_ascii=False,indent=2),encoding='utf8')
    return answer

if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--n',type=int,default=120)
    pa.add_argument('--seed',type=int,default=27011)
    pa.add_argument('--checkpoint',default='checkpoints/twm_v27_multiobs.pt')
    pa.add_argument('--out',default='results_v27/eval_27011.json')
    args=pa.parse_args()
    report=evaluate(args.n,args.seed,args.checkpoint,args.out)
    for mode,res in report['scenarios'].items():
        print(mode,[(name,v['exact'],v['cases']) for name,v in res.items()])
