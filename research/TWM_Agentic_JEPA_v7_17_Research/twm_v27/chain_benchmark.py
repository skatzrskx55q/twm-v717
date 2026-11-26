"""Autonomous TWM v2.7 rollout on separate multi-action trials."""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
from .model import load,V27Transition
from .rollout import MultiObsRollout
from .chain_data import chain_episode


def evaluate(n=20,seed=27441,lengths=(2,4,6),
             checkpoint='checkpoints/twm_v27_multiobs.pt',
             validity_checkpoint='checkpoints/twm_v25_anytime.pt',output=None):
    from twm_v26.sparse import load as load_validity
    sel=load(checkpoint)
    validity=load_validity(validity_checkpoint)
    engine=MultiObsRollout(V27Transition(sel,validity))
    rng=random.Random(seed)
    report={'seed':seed,'n_per_length':n,'validity_source':'frozen v2.5 neural head',
            'effect_source':'new v2.7 supervised selector','outcomes':{}}
    for length in lengths:
        acc={'full':0,'prefix_correct':0,'prefix_total':0,
             'invalid':0,'abstain':0,'episodes':n}
        for _ in range(n):
            task=chain_episode(rng,length,n_pairs=4)
            trace=engine.run(task.initial,task.requests)
            acc['full']+=trace.final.facts==task.truths[-1].facts and trace.status=='complete'
            acc['prefix_total']+=length
            for a,t in zip(trace.steps,task.truths):
                acc['prefix_correct']+=a.state.facts==t.facts
                acc['invalid']+=a.valid is False
            acc['abstain']+=trace.status!='complete'
        report['outcomes'][str(length)]=acc
    if output:
        Path(output).parent.mkdir(parents=True,exist_ok=True)
        Path(output).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=20)
    p.add_argument('--seed',type=int,default=27441)
    p.add_argument('--out',default='results_v27/chain_benchmark.json')
    a=p.parse_args()
    print(json.dumps(evaluate(a.n,a.seed,output=a.out),indent=2))
