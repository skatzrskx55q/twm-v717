"""Compare v2.8 fine-tune, pretrained-only, direct-role v2.7, strong symbolic.

All hidden truth is used here for scoring, never provided to predictor.
Independent held-out generative seeds have new relation/entity strings.
"""
import argparse,json,random,time
from pathlib import Path
import torch
from .data import make_remote_trial
from .model import load,V28Predictor
from .baselines import SymbolicPathBinder,SymbolicMatchedDifference
from twm_v27.model import V27Transition


def benchmark(n=35,seed=28311,depths=(2,4,7,9),difficulty='paired'):
    torch.set_num_threads(1)
    base=load(selector_variant='v27')
    tuned=load(selector_variant='v28')
    sym=SymbolicMatchedDifference(V28Predictor(SymbolicPathBinder(),tuned.selector))
    direct=V27Transition(base.selector,validity_predictor=None)
    rng=random.Random(seed);rows=[];t=time.time()
    for hop in depths:
        count=dict(neural_v28=0,neural_v27_selector=0,direct_v27=0,
                   symbolic_matched=0,neural_v28_abstain=0,symbolic_abstain=0)
        for j in range(n):
            trial=make_remote_trial(rng,split=f'heldout_{seed}',hops=hop,
                    difficulty=difficulty,pairs=3,noise=3,distractors=2)
            w,_,d=tuned.predict_audited(trial.observations,trial.target,trial.target_action)
            count['neural_v28']+=int(w.facts==trial.truth.facts and d['status']=='complete')
            count['neural_v28_abstain']+=int(d['status']!='complete')
            w,_,d=base.predict_audited(trial.observations,trial.target,trial.target_action)
            count['neural_v27_selector']+=int(w.facts==trial.truth.facts and d['status']=='complete')
            w,_,_=direct.predict_audited(trial.observations,trial.target,trial.target_action)
            count['direct_v27']+=int(w.facts==trial.truth.facts)
            w,_,d=sym.predict_audited(trial.observations,trial.target,trial.target_action)
            count['symbolic_matched']+=int(w.facts==trial.truth.facts and d['status']=='complete')
            count['symbolic_abstain']+=int(d['status']!='complete')
        rows.append({'hop':hop,'episodes':n,**count})
    return {'seed':seed,'n_per_depth':n,'difficulty':difficulty,
            'total_episodes':n*len(depths),'rows':rows,
            'elapsed_seconds':round(time.time()-t,2),
            'truth_access':'scoring only','validity':'assumed true in this benchmark'}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=28311);p.add_argument('--n',type=int,default=35)
    p.add_argument('--difficulty',choices=('paired','imperfect','unpaired'),default='paired')
    p.add_argument('--depths',type=int,nargs='+',default=[2,4,7,9]);p.add_argument('--out')
    a=p.parse_args()
    result=benchmark(a.n,a.seed,tuple(a.depths),a.difficulty)
    data=json.dumps(result,ensure_ascii=False,indent=2)
    if a.out:Path(a.out).write_text(data)
    print(data)
