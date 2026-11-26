"""Audited held-out comparison: unrolled neural v2.5 vs v2.4, fixed cap,
learned early halt, no-op and a separately labelled oracle-validity baseline.
"""
import argparse,json,random,time
from pathlib import Path
import torch
from twm_v24.train import load as load_v24
from twm_v24.baselines import oracle_gated_symbolic_join
from .data import multi_hop_episode
from .train import load


def evaluate(n=30,seed=125101,checkpoint='checkpoints/twm_v25_anytime.pt',symbolic=False):
    torch.set_num_threads(min(torch.get_num_threads(),2))
    old=load_v24()
    early=load(checkpoint,early_stop=True)
    full=load(checkpoint,early_stop=False)
    rng=random.Random(seed)
    rows=[];t0=time.perf_counter()
    with torch.no_grad():
        for depth in range(1,9):
            for valid in (True,False):
                counts={x:0 for x in ['v24','v25_early','v25_full','noop']}
                if symbolic: counts['symbolic_oracle_validity']=0
                used=[];early_valid=0;full_valid=0;ambiguous=0
                for _ in range(n):
                    t=multi_hop_episode(rng,split='test_unseen_'+str(seed),hops=depth,
                               distractors=rng.randint(2,4),valid=valid)
                    pred24,_,_=old.predict(t.demonstration,t.target,t.action)
                    pred25,ok,_=early.predict(t.demonstration,t.target,t.action)
                    pred_full,okf,_=full.predict(t.demonstration,t.target,t.action)
                    out_early=early(t.demonstration,t.target,t.action)
                    used.append(out_early['reasoning']['used_steps'])
                    early_valid+=int(ok==valid);full_valid+=int(okf==valid)
                    preds={'v24':pred24,'v25_early':pred25,'v25_full':pred_full,'noop':t.target}
                    if symbolic:preds['symbolic_oracle_validity']=oracle_gated_symbolic_join(t,max_depth=10)
                    for key,w in preds.items(): counts[key]+=int(w.facts==t.truth.facts)
                rows.append({'depth':depth,'valid':valid,'n':n,'correct':counts,
                    'fractions':{k:round(v/n,4) for k,v in counts.items()},
                    'early_validity_correct':early_valid,'full_validity_correct':full_valid,
                    'used_steps_mean':round(sum(used)/len(used),2),
                    'used_steps_range':[min(used),max(used)]})
                print(depth,'valid' if valid else 'invalid',counts,
                      'mean early steps',rows[-1]['used_steps_mean'],flush=True)
    return {'seed':seed,'n_per_category':n,'rows':rows,
            'runtime_s':round(time.perf_counter()-t0,2),
            'train_depths':'1..4','unseen_depths':'5..8','max_recurrent_steps':10,
            'symbolic_baseline_uses_truth_validity':bool(symbolic),
            'notes':['The same generator grammar is used for train/test, with disjoint IDs/seeds.',
             'Early stop and full unroll use IDENTICAL trained checkpoint.',
             'Graph edge label/position equality is supplied as a syntactic inductive bias.',
             'The symbolic reference is not called during neural inference.',
             'No result implies learned general physical or logical law discovery.']}


def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=30)
    p.add_argument('--seed',type=int,default=125101)
    p.add_argument('--checkpoint',default='checkpoints/twm_v25_anytime.pt')
    p.add_argument('--symbolic',action='store_true')
    p.add_argument('--json',default='results_v25/benchmark.json')
    a=p.parse_args()
    path=a.json;del a.json
    out=evaluate(**vars(a));p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':main()
