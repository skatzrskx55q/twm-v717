"""Independent rule-accuracy and heldout-state evaluation; oracle only in data.py."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from twm.schema import World
from twm_v30.model import load as load_predictor,predict
from twm_v34.induce import HypothesisRanker,features,mdl_score,_candidate_key,load_ranker
from .data import generate
from .model import load as load_new,encode


def group(new,old,predictor,seeds,effects,confounded=False,force_arity=4,max_pool=5,predict_limit=4):
    count={'n':0,'representable':0,'set_neural_correct':0,'old_neural_correct':0,
           'mdl_correct':0,'set_neural_pred_correct':0,'old_neural_pred_correct':0,
           'mdl_pred_correct':0,'predictions_per_evaluated_world':2,'evaluated_worlds':0,'average_candidates':0}
    for index,seed in enumerate(seeds):
        ep=generate(seed,effect_count=effects,challenge=True,
                    correlated_noise=confounded,force_arity=force_arity)
        pack=encode(ep.observations,max_effects=5,max_pool=max_pool)
        candidates=pack.candidates
        truth=_candidate_key(ep.truth)
        count['n']+=1;count['average_candidates']+=len(candidates)
        if not candidates:continue
        ctx=None
        vec=torch.tensor([features(r,ep.observations,ctx) for r in candidates],dtype=torch.float32)
        new.eval();old.eval()
        with torch.no_grad():
            new_idx=int(new(pack).argmax().item())
            old_idx=int(old(vec).argmax().item())
        # The MDL control uses exactly the same candidate pool and observations.
        mdl_idx=max(range(len(candidates)),key=lambda i:mdl_score(vec[i].tolist()))
        selections={'set_neural':candidates[new_idx],
                    'old_neural':candidates[old_idx],
                    'mdl':candidates[mdl_idx]}
        count['representable']+=int(any(_candidate_key(x)==truth for x in candidates))
        for name,rule in selections.items():
            count[f'{name}_correct']+=int(_candidate_key(rule)==truth)
            if index>=predict_limit:continue
            for before,action,expected,valid in ep.held_out[:2]:
                world=World(before.entities,before.facts,{rule.action:rule})
                outcome=predict(predictor,world,action)
                count[f'{name}_pred_correct']+=int(outcome.valid==valid and outcome.state.facts==expected.facts)
        if index<predict_limit:count['evaluated_worlds']+=1
    count['average_candidates']=round(count['average_candidates']/max(1,count['n']),2)
    return count


def benchmark(n=60,seed=355011,save=None):
    torch.set_num_threads(1)
    new=load_new('checkpoints/twm_v35_set.pt')
    old=load_ranker('checkpoints/twm_v34_ranker.pt')
    predictor=load_predictor('checkpoints/twm_v30_rules.pt')
    scenarios={
        'one_effect':(1,False),
        'two_effects':(2,False),
        'three_effects':(3,False),
        'four_effects_seen_in_training':(4,False),
        'four_effects_with_correlated_noise':(4,True),
        'five_effects_unseen_in_training':(5,False),
    }
    results={k:group(new,old,predictor,
                     [seed+i*37+group_index*100003 for i in range(n)],
                     effect_count,confounded=noise)
             for group_index,(k,(effect_count,noise)) in enumerate(scenarios.items())}
    report={'n_per_scenario':n,'seed':seed,
            'scenarios':results,'train_val_seed_overlap':False,
            'candidate_pool_limit':5,
            'note':'All three methods score the identical candidate pool; heldout transitions predicted by frozen v3.0 neural transition.'}
    if save:
        p=Path(save);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=60)
    ap.add_argument('--seed',type=int,default=355011)
    ap.add_argument('--save',default='results_v35/benchmark_a.json')
    a=ap.parse_args();print(json.dumps(benchmark(a.n,a.seed,a.save),indent=2))
