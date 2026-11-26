"""Held-out synthetic evaluations. Ground truth belongs ONLY to this module.

The XOR and XNOR laws are NOT available in v4.0 training. Their truth tables
here generate offline measurements and labels, never inference-time outputs.
"""
from __future__ import annotations
import argparse,json,random
from dataclasses import replace
from pathlib import Path
from twm.schema import Atom
from twm_v34.induce import Observation
from twm_v39.data import make_transfer
from twm_v39.model import load as load_old
from twm_v38.model import MODES
from .model import load as load_open,collect
from .baselines import predict as empirical_predict
import torch


def heldout_task(seed,hops=4,mode=(True,False,False),family='binary',law='xor'):
    task=make_transfer(seed,hops=hops,mode=mode,family=family,effects=3)
    effect_names={a.pred for a in task.observations[-1].after.facts if a.pred.startswith('fx_')}
    if len(effect_names)!=3:raise RuntimeError('Invalid synthetic test: missing effects')
    seen=[]
    for o in task.observations:
        x=tuple((bool(o.attempted),)+tuple(any(f.pred==p for f in o.before.facts) for p in task.contexts))
        fire=(sum(x)%2==1) if law=='xor' else (sum(x)%2==0)
        present={f for f in o.after.facts if f.pred not in effect_names}
        if fire:
            # Evaluation-only synthetic truth: recover source terminal endpoint.
            endpoint=next(z for z in o.before.entities if z.endswith(f'_{hops}'))
            present.update(Atom(p,(endpoint,)) for p in effect_names)
        seen.append(Observation(o.before,o.action,o.after.with_facts(present),o.attempted,o.succeeded))
    future=set(task.target.facts)
    fire=(sum(mode)%2==1) if law=='xor' else (sum(mode)%2==0)
    if fire:
        future.update(Atom(p,(task.correct_effect_target,)) for p in effect_names)
    return replace(task,observations=tuple(seen),truth=task.target.with_facts(future))


def benchmark(n=30,seed=40081,output=None):
    torch.set_num_threads(1)
    new=load_open();old=load_old()
    results={'model':'TWM v4.0 open observed-law meta learner','seed':seed,'n_per_family':n,
             'train_excludes':['xor','xnor'],'groups':{},'false_positives':{},
             'unobserved':{},'old_baseline_scope':'17 fixed monotone laws'}
    # full 8 experiences held out at test, across two unseen Boolean laws.
    for law in ('xor','xnor'):
        group={'n':0,'new_exact':0,'old_exact':0,'new_complete':0,'empirical_exact':0,
               'observed_mismatch_flag':0,'unseen_law_mismatch_probability':[]}
        for i in range(n):
            mode=MODES[(i*3+2)%8];hops=(2,4,7,9)[i%4]
            family=('binary','ternary','quaternary','fork')[i%4]
            t=heldout_task(seed+101*i,hops,mode,family,law)
            a=new.predict(t.observations,t.target,t.action,t.contexts,attempted=mode[0])
            b=old.predict(t.observations,t.target,t.action,t.contexts,attempted=mode[0])
            c=empirical_predict(t.observations,t.target,t.action,t.contexts,attempted=mode[0])
            group['empirical_exact']+=c.status=='complete' and c.world.facts==t.truth.facts
            group['n']+=1
            group['new_exact']+=a.world.facts==t.truth.facts and a.status=='complete'
            group['old_exact']+=b.world.facts==t.truth.facts and b.status=='complete'
            group['new_complete']+=a.status=='complete'
            probs=a.diagnostics.get('catalog_mismatch_probability',[])
            if probs:
                group['observed_mismatch_flag']+=all(v>=.5 for v in probs)
                group['unseen_law_mismatch_probability'].append(round(sum(probs)/len(probs),5))
        results['groups'][law]=group
    # True-known rules from v3.9 generator remain the control.
    matched={'n':0,'new_exact':0,'old_exact':0,'empirical_exact':0,'known_law_not_misflagged':0}
    for i in range(n):
        mode=MODES[(i*5+1)%8];hops=(2,4,7,9)[i%4]
        t=make_transfer(seed+5000+i,hops=hops,mode=mode,
                        family=('binary','ternary','quaternary','fork')[i%4])
        a=new.predict(t.observations,t.target,t.action,t.contexts,attempted=mode[0])
        b=old.predict(t.observations,t.target,t.action,t.contexts,attempted=mode[0])
        c=empirical_predict(t.observations,t.target,t.action,t.contexts,attempted=mode[0])
        matched['empirical_exact']+=c.status=='complete' and c.world.facts==t.truth.facts
        matched['n']+=1
        matched['new_exact']+=a.status=='complete' and a.world.facts==t.truth.facts
        matched['old_exact']+=b.status=='complete' and b.world.facts==t.truth.facts
        flags=a.diagnostics.get('catalog_mismatch_probability',[])
        if flags:matched['known_law_not_misflagged']+=all(f<.5 for f in flags)
    results['groups']['known_rules']=matched
    # Withheld query measurement: MUST abstain, never pretend it knows full truth.
    budgets={}
    for k in (2,4,6,7):
        group={'n':0,'abstained_or_unchanged':0,'insufficient_evidence':0,'exact_when_unseen':0}
        for i in range(n):
            mode=MODES[7];t=heldout_task(seed+17000+i,4,mode,'binary','xor')
            # Remove mode 7 and keep only k of the other 7 modes.
            subset=t.observations[:k]
            a=new.predict(subset,t.target,t.action,t.contexts,attempted=mode[0])
            group['n']+=1;group['abstained_or_unchanged']+=a.world.facts==t.target.facts
            group['insufficient_evidence']+=a.status=='insufficient_evidence'
            group['exact_when_unseen']+=a.status=='complete' and a.world.facts==t.truth.facts
        budgets[str(k)]=group
    results['unobserved']=budgets
    if output:
        Path(output).parent.mkdir(exist_ok=True,parents=True)
        Path(output).write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(results,ensure_ascii=False,indent=2))
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=30)
    p.add_argument('--seed',type=int,default=40081);p.add_argument('--out',default='results_v40/benchmark.json')
    a=p.parse_args();benchmark(a.n,a.seed,a.out)
