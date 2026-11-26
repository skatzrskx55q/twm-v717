"""EVALUATION ONLY. Strong *symbolic* controls; NOT imported by inference."""
from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
import torch
from twm.oracle import step as symbolic_step
from twm_v28.model import V28Predictor
from twm_v28.baselines import SymbolicPathBinder,SymbolicMatchedDifference
from .hybrid import load
from .data import make_mixed_trial


def run(n=12,seed=31333,depths=(2,4,7)):
    torch.set_num_threads(1)
    rng=random.Random(seed)
    model=load()
    baseline=SymbolicMatchedDifference(
        V28Predictor(SymbolicPathBinder(),model.empirical_model.selector))
    cases=[];t0=time.time()
    for depth in depths:
        ok=0;neural=0;abstained=0
        for i in range(n):
            t=make_mixed_trial(rng,depth,difficulty='paired')
            stated,legal=symbolic_step(t.world,t.action)
            # A symbolic law interpreter handles only DECLARED effects.
            # A symbolic causal matched-difference and graph matching baseline
            # handles effects from observations absent from declared rules.
            remote,_,diag=baseline.predict_audited(t.observations,t.world,t.action)
            if diag['status']=='complete' and legal:
                additions=remote.facts-t.world.facts
                removals=t.world.facts-remote.facts
                joined=stated.with_facts((stated.facts|additions)-removals)
                ok+=int(joined.facts==t.truth.facts)
            else:abstained+=1
            got=model.predict(t.world,t.action,t.observations,'partial')
            neural+=int(got.status=='complete' and got.state.facts==t.truth.facts)
        cases.append(dict(depth=depth,n=n,symbolic_exact=ok,
                          hybrid_exact=neural,symbolic_abstain=abstained))
    return dict(seed=seed,rows=cases,elapsed_seconds=round(time.time()-t0,2),
                note='Evaluation-only symbolic oracle + symbolic graph alignment and matched intervention difference. Not used in inference.')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=12)
    ap.add_argument('--seed',type=int,default=31333)
    ap.add_argument('--save',default='results_v31/symbolic_comparison.json')
    a=ap.parse_args()
    r=run(n=a.n,seed=a.seed)
    s=json.dumps(r,ensure_ascii=False,indent=2)
    print(s)
    Path(a.save).write_text(s+'\n',encoding='utf-8')
