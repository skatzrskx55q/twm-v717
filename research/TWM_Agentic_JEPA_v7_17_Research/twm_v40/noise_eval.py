"""Noise stress test, outside inference. Truth labels do not enter the model."""
from __future__ import annotations
import argparse,json,random
from dataclasses import replace
from pathlib import Path
import torch
from twm.schema import Atom
from twm_v34.induce import Observation
from twm_v38.model import MODES
from .benchmark import heldout_task
from .model import load
from .baselines import predict as empirical_predict


def evaluate(n=120,seed=40277,noise=0.05,out=None):
    torch.set_num_threads(1)
    net=load();r=random.Random(seed)
    report={'n':n,'seed':seed,'noise_rate':noise,'v40_exact':0,
            'empirical_exact':0,'v40_abstentions':0,'corrupt_measurements':0}
    for i in range(n):
        mode=MODES[(i*3+1)%8]
        t=heldout_task(seed+71*i,4,mode,'binary','xor')
        effects={f.pred for f in t.observations[-1].after.facts if f.pred.startswith('fx_')}
        altered=[]
        for o in t.observations:
            facts=set(o.after.facts)
            endpoint=next(x for x in o.before.entities if x.endswith('_4'))
            for pred in effects:
                if r.random()<noise:
                    fact=Atom(pred,(endpoint,))
                    if fact in facts:facts.remove(fact)
                    else:facts.add(fact)
                    report['corrupt_measurements']+=1
            altered.append(Observation(o.before,o.action,o.after.with_facts(facts),o.attempted,o.succeeded))
        a=net.predict(altered,t.target,t.action,t.contexts,attempted=mode[0])
        b=empirical_predict(altered,t.target,t.action,t.contexts,attempted=mode[0])
        report['v40_exact']+=a.status=='complete' and a.world.facts==t.truth.facts
        report['empirical_exact']+=b.status=='complete' and b.world.facts==t.truth.facts
        report['v40_abstentions']+=a.status!='complete'
    if out:
        Path(out).parent.mkdir(parents=True,exist_ok=True)
        Path(out).write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2));return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=120)
    p.add_argument('--seed',type=int,default=40277);p.add_argument('--noise',type=float,default=.05)
    p.add_argument('--out',default='results_v40/noise_5pct.json')
    a=p.parse_args();evaluate(a.n,a.seed,a.noise,a.out)
