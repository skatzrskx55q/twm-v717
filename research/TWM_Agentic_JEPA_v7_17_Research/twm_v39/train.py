"""Training-only synthetic finite causal grammar for the v3.9 learned outcome head.

Ground-truth TABLE exists here to supervise binary outcomes for held-out target
modes; it is not imported by the inference module. Frozen v3.8 posterior and
v2.5 graph pointer come from their original checkpoint weights.
"""
import argparse, json, random
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v38.model import load as load_causal, TABLE
from twm_v38.train import make_data
from .model import LearnedOutcomeDecoder


def make_xy(n,seed,net):
    features,labels=make_data(n,seed,noise=.035)
    rng=random.Random(seed+9102)
    indices=torch.tensor([rng.randrange(8) for _ in range(n)],dtype=torch.long)
    with torch.no_grad():post=net(features).softmax(-1)
    onehot=F.one_hot(indices,8).float()
    target=torch.tensor([TABLE[int(l)][int(m)] for l,m in zip(labels,indices)],dtype=torch.float32)
    x=torch.cat((features,post,onehot),dim=-1)
    return x,target


def train(n=45000,epochs=22,seed=3901,out='checkpoints/twm_v39_outcome.pt'):
    torch.set_num_threads(1);torch.manual_seed(seed)
    frozen=load_causal('checkpoints/twm_v38_multifactor.pt')
    x,y=make_xy(n,seed,frozen)
    vx,vy=make_xy(max(5000,n//5),seed+4999,frozen)
    model=LearnedOutcomeDecoder(hidden=96)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0005)
    best=-1.;logs=[];path=Path(out);path.parent.mkdir(parents=True,exist_ok=True)
    for ep in range(epochs):
        model.train()
        for idx in torch.randperm(n).split(512):
            optimizer.zero_grad()
            loss=F.binary_cross_entropy_with_logits(model.net(x[idx]).flatten(),y[idx])
            loss.backward();optimizer.step()
        model.eval()
        with torch.no_grad():
            probabilities=model.net(vx).flatten().sigmoid()
            score=float(((probabilities>=.5).float()==vy).float().mean())
            vloss=float(F.binary_cross_entropy(probabilities,vy))
        logs.append({'epoch':ep+1,'accuracy':score,'loss':vloss})
        if score>best:
            best=score
            torch.save({'format':'twm_v39_outcome_v1','hidden':model.hidden,
                        'state':model.state_dict()},path)
        if ep==0 or (ep+1)%5==0 or ep+1==epochs:
            print(f'epoch={ep+1} holdout_accuracy={score:.4f} loss={vloss:.4f}',flush=True)
    info={'seed':seed,'n_train_effect_samples':n,'n_val_effect_samples':len(vy),
          'epochs':epochs,'best_val_accuracy':best,
          'architecture':'v38 frozen 17-class posterior + direct learned mode-conditioned outcome MLP',
          'scope':'Only 17 fixed monotone Boolean laws of action and 2 contexts',
          'history':logs}
    Path(str(path)+'.train.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=45000)
    p.add_argument('--epochs',type=int,default=22)
    p.add_argument('--seed',type=int,default=3901)
    a=p.parse_args();print(json.dumps(train(**vars(a)),ensure_ascii=False))
