"""Independent v3.1 mixed-source evaluation. No benchmark truth in inference."""
from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
import torch
from .hybrid import load
from .data import make_mixed_trial
from twm_v30.model import predict as rule_predict


def evaluate(n_per_depth=15,depths=(2,4,7),seed=31001,
             difficulty='paired',check_invalid=True):
    torch.set_num_threads(1)
    rng=random.Random(seed);engine=load();t0=time.time();rows=[]
    for depth in depths:
        counts=dict(n=0,hybrid_exact=0,rule_only_exact=0,
                    empirical_only_exact=0,hybrid_abstain=0,
                    hybrid_validity_correct=0,declared_exact=0,
                    observed_effect_exact=0)
        for _ in range(n_per_depth):
            case=make_mixed_trial(rng,depth=depth,difficulty=difficulty,
                                  invalid=False)
            fused=engine.predict(case.world,case.action,case.observations,'partial')
            old=rule_predict(engine.rule_model,case.world,case.action)
            empirical,_,_=engine.empirical_model.predict_audited(
                case.observations,case.world,case.action)
            counts['n']+=1
            counts['hybrid_exact']+=int(fused.valid is True and fused.status=='complete'
                                        and fused.state.facts==case.truth.facts)
            counts['rule_only_exact']+=int(old.state.facts==case.truth.facts)
            counts['empirical_only_exact']+=int(empirical.facts==case.truth.facts)
            counts['hybrid_abstain']+=int(fused.status!='complete')
            counts['hybrid_validity_correct']+=int(fused.valid==case.legal)
            counts['declared_exact']+=int(old.state.facts==case.rule_only_truth.facts)
            counts['observed_effect_exact']+=int(
                (fused.state.facts-case.rule_only_truth.facts)==
                (case.truth.facts-case.rule_only_truth.facts) and
                (case.rule_only_truth.facts-fused.state.facts)==
                (case.rule_only_truth.facts-case.truth.facts))
        if check_invalid:
            for _ in range(max(1,n_per_depth//5)):
                x=make_mixed_trial(rng,depth=depth,invalid=True,
                                   difficulty=difficulty)
                got=engine.predict(x.world,x.action,x.observations,'partial')
                assert got.status=='invalid_action' and got.valid is False
                assert got.state.facts==x.world.facts
        rows.append(dict(depth=depth,**counts))
    return dict(seed=seed,difficulty=difficulty,n_per_depth=n_per_depth,
                rows=rows,elapsed_seconds=round(time.time()-t0,2),
                notes='Paired synthetic generator; frozen v3.0 and v2.8, no new weights; symbolic composition baseline can match this task.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=15)
    p.add_argument('--seed',type=int,default=31001)
    p.add_argument('--difficulty',default='paired',choices=['paired','imperfect','unpaired'])
    p.add_argument('--save',default=None)
    a=p.parse_args();x=evaluate(a.n,seed=a.seed,difficulty=a.difficulty)
    output=json.dumps(x,ensure_ascii=False,indent=2)
    print(output)
    if a.save:
        path=Path(a.save);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(output+'\n',encoding='utf-8')
