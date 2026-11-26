"""Independent exact-set / exact-rule metrics. Oracle exclusively in data generator.

Same test episodes go to v3.6 and a transparent statistical baseline.
Separate candidate recall, effect choice, and precondition choice. Never count
'abstain' as exact state. No hidden transition output enters the predictors.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from twm_v34.induce import _candidate_key
from .model import load_guard
from .data import generate
from .model import load as load_effect,induce,effects_evidence


def statistics_baseline(obs):
    """Conservative non-neural evidence baseline: effect in all successful
    trials and absent in failures and control observations."""
    evidence=effects_evidence(obs)
    effects=set()
    for key,features in zip(evidence.templates,evidence.features.tolist()):
        success,failure,control=features[:3]
        if success>=.999 and failure<.001 and control<.001:
            effects.add(key)
    return effects


def group(net,guard,seed,n,count,confounded=False,threshold=.5,guard_threshold=.5,n_conditions=2,n_failure=3):
    stats={'worlds':n,'effect_count':count,'condition_count':n_conditions,'negative_trials':n_failure,'confounded':confounded,
           'true_effects_witnessed':0,'v36_exact_effect_set':0,
           'v36_exact_rule':0,'baseline_exact_effect_set':0,
           'v36_effect_precision_numerator':0,'v36_effect_precision_denominator':0,
           'v36_effect_recall_numerator':0,'v36_effect_recall_denominator':0,
           'v36_abstained':0,'mean_witnessed_pool':0,'v35_cardinality_upper_bound':0}
    for i in range(n):
        ep=generate(seed+i*61,effect_count=count,correlated_noise=confounded,
                force_arity=2+(i%3),challenge=i%4!=0,n_conditions=n_conditions,n_failure=n_failure)
        e=effects_evidence(ep.observations)
        truth={('add',x) for x in ep.truth.additions}|{('remove',x) for x in ep.truth.removals}
        pool=set(e.templates)
        stats['true_effects_witnessed']+=int(truth<=pool)
        stats['mean_witnessed_pool']+=len(pool)
        baseline=statistics_baseline(ep.observations)
        stats['baseline_exact_effect_set']+=int(baseline==truth)
        result=induce(ep.observations,net,guard,threshold=threshold,guard_threshold=guard_threshold)
        if result.rule is None:
            stats['v36_abstained']+=1
            continue
        predicted={('add',x) for x in result.rule.additions}|{('remove',x) for x in result.rule.removals}
        stats['v36_exact_effect_set']+=int(predicted==truth)
        stats['v36_exact_rule']+=int(_candidate_key(result.rule)==_candidate_key(ep.truth))
        stats['v36_effect_precision_numerator']+=len(predicted & truth)
        stats['v36_effect_precision_denominator']+=len(predicted)
        stats['v36_effect_recall_numerator']+=len(predicted & truth)
        stats['v36_effect_recall_denominator']+=len(truth)
        # Legacy bounded generator has hard <=5 cap; this is an *upper bound*,
        # not a claim about its actual chosen accuracy.
        stats['v35_cardinality_upper_bound']+=int(count<=5)
    stats['mean_witnessed_pool']=round(stats['mean_witnessed_pool']/n,2)
    for name in ('v36_exact_effect_set','v36_exact_rule',
                 'baseline_exact_effect_set','true_effects_witnessed','v35_cardinality_upper_bound'):
        stats[name+'_rate']=round(stats[name]/n,4)
    return stats


def benchmark(n=45,seed=360601,threshold=None,out=None):
    torch.set_num_threads(1)
    net=load_effect('checkpoints/twm_v36_effect.pt')
    guard=load_guard('checkpoints/twm_v36_guard.pt')
    guard_threshold=json.loads(Path('checkpoints/twm_v36_guard.train.json').read_text())['threshold']
    if threshold is None:
        training=json.loads(Path('checkpoints/twm_v36_effect.train.json').read_text())
        threshold=training['threshold']
    groups=[(1,False,2,3),(3,False,2,3),(5,False,2,3),(6,False,2,3),(8,False,2,3),
            (4,True,2,3),(6,True,2,3),(8,True,2,3),
            (6,False,4,3),(6,False,4,6)]
    results={f'{count}_effects'+('_confounded' if noise else '')+('_four_conditions' if cond==4 else '')+('_six_failure_trials' if failures==6 else ''):
        group(net,guard,seed+ix*1000003,n,count,noise,threshold,guard_threshold,cond,failures)
        for ix,(count,noise,cond,failures) in enumerate(groups)}
    report={'seed':seed,'n_per_group':n,'threshold_validation_selected':threshold, 'guard_threshold_validation_selected':guard_threshold,
            'groups':results,'description':'Full exact-rule score includes v3.5 guard selector. Non-neural baseline scores effect sets only. v3.5 candidate upper bound assumes max_effects=5; it is not a measured model score.',
            'not_evidence_of':'Causal identifiability under perfect action-correlated confounding; open vocabulary physics; learned experimental planning.'}
    if out:
        p=Path(out);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(report,indent=2),encoding='utf8')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=360601)
    p.add_argument('--n',type=int,default=45)
    p.add_argument('--out',default='results_v36/benchmark_a.json')
    args=p.parse_args()
    r=benchmark(n=args.n,seed=args.seed,out=args.out)
    print(json.dumps({k:{'v36_rule':v['v36_exact_rule'],
              'v36_effects':v['v36_exact_effect_set'],
              'baseline_effects':v['baseline_exact_effect_set'],
              'witnessed':v['true_effects_witnessed']} for k,v in r['groups'].items()},indent=2))
