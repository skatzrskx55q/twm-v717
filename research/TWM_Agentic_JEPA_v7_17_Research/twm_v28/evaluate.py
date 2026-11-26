"""Independent synthetic evaluation; this module alone reads trial.truth."""
import argparse,json,random,time
import torch
from .data import make_remote_trial
from .model import load
from twm_v27.model import V27Transition

def run(n=25,seed=28113,depths=(2,4,7),difficulty='paired',distractors=2):
    torch.set_num_threads(1)
    rng=random.Random(seed)
    model=load(validity=False)
    old=V27Transition(model.selector,validity_predictor=None)
    rows=[];start=time.time()
    for depth in depths:
        count=0;baseline=0;abstain=0;deltas=[]
        for ix in range(n):
            trial=make_remote_trial(rng,split=f'eval{seed}',hops=depth,
                  difficulty=difficulty,distractors=distractors,pairs=3,noise=3)
            pred,_,audit=model.predict_audited(trial.observations,trial.target,trial.target_action)
            count+=(pred.facts==trial.truth.facts and audit['status']=='complete')
            abstain+=(audit['status']!='complete')
            old_pred,_,_=old.predict_audited(trial.observations,trial.target,trial.target_action)
            baseline+=(old_pred.facts==trial.truth.facts)
            deltas.append(audit['applied'])
        rows.append({'hops':depth,'n':n,'v28_exact':count,'v27_direct_exact':baseline,
                     'abstentions':abstain,'mean_applied':sum(deltas)/max(len(deltas),1)})
    return {'seed':seed,'difficulty':difficulty,'n_per_depth':n,
            'rows':rows,'seconds':round(time.time()-start,2)}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=25)
    p.add_argument('--seed',type=int,default=28113)
    p.add_argument('--difficulty',choices=['paired','imperfect','unpaired'],default='paired')
    p.add_argument('--depths',type=int,nargs='+',default=[2,4,7])
    a=p.parse_args();print(json.dumps(run(a.n,a.seed,tuple(a.depths),a.difficulty),ensure_ascii=False,indent=2))
