"""v4.7 deterministic, no-oracle inference regression suite.

Produces finite synthetic evaluation with exact state and renaming metrics.
The generator and reference world are imported here, NOT in the predictor.
"""
import argparse,json,random,time
from pathlib import Path
from twm_v46.data import sample_task
from .model import load, transition_predict
from .qa import run_suite


def benchmark(seed=47019, per_group=6, variants=5, weights='checkpoints/twm_v46_graph.pt', out=None):
    model=load(weights)
    rng=random.Random(seed)
    groups=[('depth2',2,2,'valid'),('depth4',4,3,'valid'),('depth6_ood',6,3,'valid'),
            ('depth7_arity4',7,4,'valid'),('broken',4,3,'broken'),
            ('ambiguous',3,2,'ambiguous'),('mismatched',4,3,'mismatched')]
    data={};count=0
    start=time.perf_counter()
    for name,depth,arity,mode in groups:
        tasks=[sample_task(rng,depth=depth,arity=arity,mode=mode,effects=2,decoy=name=='depth4')
               for _ in range(per_group)]
        validations=[]
        for t in tasks:
            p=transition_predict(model,t.demo,t.target,t.action)
            if mode=='valid':
                validations.append(p.status=='predicted' and p.world.facts==t.expected.facts)
            else:
                validations.append(p.status in ('unchanged','abstained') and p.world.facts==t.target.facts)
        obs=run_suite(model,tasks,variants=variants,seed=seed+len(data))
        data[name]={'cases':len(tasks),'task_correct':sum(validations),
                    'renaming_trials':len(obs),'renaming_equivariant':sum(x['same'] for x in obs),
                    'type':('exact_state' if mode=='valid' else 'correct_refusal')}
        count+=len(obs)
    report={'version':'v4.7','seed':seed,'weights':str(weights),'per_group':per_group,
            'renames_per_case':variants,'renaming_total':count,
            'renaming_passed':sum(v['renaming_equivariant'] for v in data.values()),
            'test_groups':data,
            'checkpoint_note':'Uses unchanged trained v4.6 weights; no retraining',
            'limitations':'Single corridor graph grammar; copied support effect predicates; no general theorem of equivariance; not a causal law discovery benchmark',
            'elapsed_seconds':round(time.perf_counter()-start,3)}
    if out:
        dest=Path(out);dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=47019)
    parser.add_argument('--cases',type=int,default=6)
    parser.add_argument('--renames',type=int,default=5)
    parser.add_argument('--out',default='experiments/v47/benchmark.json')
    args=parser.parse_args()
    r=benchmark(seed=args.seed,per_group=args.cases,variants=args.renames,out=args.out)
    print(json.dumps({'renaming':f"{r['renaming_passed']}/{r['renaming_total']}",
                      'groups':{k:(v['task_correct'],v['cases']) for k,v in r['test_groups'].items()}},ensure_ascii=False))
