"""Controlled independent cardinality ablation: same architecture, different effect-count training."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from twm_v34.induce import _candidate_key,features,mdl_score
from .data import generate
from .model import load,encode


def test(n=40,seed=359017,save=None):
    torch.set_num_threads(1)
    models={'trained_up_to_3':load('checkpoints/twm_v35_set_train_upto3.pt'),
            'trained_up_to_4':load('checkpoints/twm_v35_set.pt')}
    report={}
    for effect_count in (1,2,3,4,5):
        stats={'n':n,'candidate_coverage':0,'trained_up_to_3':0,
               'trained_up_to_4':0,'statistical_mdl':0}
        for i in range(n):
            ep=generate(seed+effect_count*100003+i*29,effect_count=effect_count,
                        correlated_noise=i%4==0,force_arity=4)
            pack=encode(ep.observations,max_effects=5,max_pool=5)
            truth=_candidate_key(ep.truth)
            stats['candidate_coverage']+=int(any(_candidate_key(r)==truth for r in pack.candidates))
            with torch.no_grad():
                for name,model in models.items():
                    idx=int(model(pack).argmax().item())
                    stats[name]+=int(_candidate_key(pack.candidates[idx])==truth)
            vec=torch.tensor([features(r,ep.observations) for r in pack.candidates])
            idx=max(range(len(pack.candidates)),key=lambda k:mdl_score(vec[k].tolist()))
            stats['statistical_mdl']+=int(_candidate_key(pack.candidates[idx])==truth)
        report[str(effect_count)]=stats
    result={'seed':seed,'cases_per_effect_count':n,'by_effect_count':report,
            'note':'Two identical ranker architectures differ in training effect-count support. Test seeds are distinct from training and validation. All rankers use same candidate pool.'}
    if save:
        p=Path(save);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=40)
    p.add_argument('--seed',type=int,default=359017)
    p.add_argument('--save',default='results_v35/ablation.json')
    a=p.parse_args();print(json.dumps(test(a.n,a.seed,a.save),indent=2))
