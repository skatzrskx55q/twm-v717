"""v3.9 supervised graph-reliability training ONLY, never imported at inference.

Positive: one identifiable remote endpoint. Negative: broken route or
an observationally identical twin endpoint. Synthetic family label is used
ONLY to train the confidence head, never to choose a target edit at inference.
"""
import argparse, json, random
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v23.types import Demonstration
from twm_v25.train import load as load_aligner
from twm_v29.predictor import GroundingConfidence, feature_rows
from .data import make_transfer


def data(n_each,seed,aligner,families=('binary','ternary','broken','tied')):
    rng=random.Random(seed)
    features=[];labels=[];counts={}
    for family in families:
        count=0
        for i in range(n_each):
            task=make_transfer(rng.randrange(1_000_000,2_000_000_000),
                 hops=rng.randint(2,8),effects=3,mode=(True,True,True),
                 family=family,distractors=rng.randint(1,4))
            src=task.observations[-1]
            with torch.no_grad():
                tup=aligner(Demonstration(src.before,src.action,src.after),
                            task.target,task.action,force_full=True)
            remote=next(a for a in src.after.facts-src.before.facts if a.pred.startswith('fx_'))
            rows=feature_rows(tup,remote.args,set(src.action.args),src.before,task.target)
            if not rows:raise RuntimeError('Missing training example')
            features.extend(rows)
            labels.extend([int(family in ('binary','ternary','quaternary'))]*len(rows))
            count+=len(rows)
        counts[family]=count
    return torch.tensor(features),torch.tensor(labels,dtype=torch.float32),counts


def train(n_each=300,epochs=160,seed=3911,out='checkpoints/twm_v39_grounding.pt'):
    torch.set_num_threads(1);torch.manual_seed(seed)
    aligner=load_aligner('checkpoints/twm_v25_anytime.pt',early_stop=False).aligner.eval()
    x,y,fam=data(n_each,seed,aligner)
    vx,vy,valfam=data(max(100,n_each//3),seed+45211,aligner)
    model=GroundingConfidence();model.mean.copy_(x.mean(0));model.std.copy_(x.std(0).clamp(min=.05))
    opt=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.001)
    best=-1.;score_history=[];chosen=None
    for ep in range(epochs):
        model.train();opt.zero_grad();logits=model(x)
        loss=F.binary_cross_entropy_with_logits(logits,y)
        loss.backward();opt.step();model.eval()
        with torch.no_grad():
            prob=model(vx).sigmoid()
            correct=((prob>=.5)==vy.bool()).float()
            acc=float(correct.mean())
            val_loss=float(F.binary_cross_entropy(prob,vy))
        if acc>best:
            best=acc;chosen={k:v.detach().clone() for k,v in model.state_dict().items()}
        score_history.append({'epoch':ep+1,'accuracy':acc,'loss':val_loss})
        if ep in (0,19,59,119,epochs-1):print('epoch',ep+1,'val_accuracy',round(acc,4),flush=True)
    model.load_state_dict(chosen)
    with torch.no_grad():
        vprobs=model(vx).sigmoid();ix=0;by_family={}
        for key,size in valfam.items():
            by_family[key]=round(float(((vprobs[ix:ix+size]>=.5)==vy[ix:ix+size].bool()).float().mean()),4)
            ix+=size
    path=Path(out);path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'format':'twm_v39_grounding_v1','state':model.state_dict()},path)
    summary={'seed':seed,'train_examples':len(y),'validation_examples':len(vy),
             'train_families':fam,'validation_accuracy':best,
             'val_family_accuracy':by_family,'epochs':epochs,'history':score_history,
             'held_out_family':'quaternary (not present in calibration training)'}
    Path(str(path)+'.train.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n-each',type=int,default=300)
    p.add_argument('--epochs',type=int,default=160)
    p.add_argument('--seed',type=int,default=3911)
    a=p.parse_args();d=train(**vars(a));print({k:v for k,v in d.items() if k!='history'})
