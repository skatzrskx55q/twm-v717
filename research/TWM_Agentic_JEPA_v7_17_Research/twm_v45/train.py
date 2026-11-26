"""Global episodic training: true hypothesis appears only in this OFFLINE file.

After training one set of scorer weights works on new worlds without re-fitting.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .meta import ParityMetaLearner
from .data import make_episode


def train(seed=45001,steps=850,lr=.003,save=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=ParityMetaLearner(hidden=32)
    optim=torch.optim.AdamW(net.parameters(),lr=lr)
    history=[]
    for step in range(steps):
        optim.zero_grad()
        losses=[]
        # Train only on interactions of 1..4 factors; 5+ are true held-out orders.
        for _ in range(12):
            n=int(rng.choice([6,7,8]))
            k=int(rng.choice([1,2,3,4]))
            support=int(rng.choice([16,24,32,40]))
            x,y,q,t,mask,sign=make_episode(rng,n,k,'parity',support,8)
            X,Y,Q,T=map(torch.from_numpy,(x,y,q,t))
            out,weights,_=net.predict(X,Y,Q)
            expected=(T+1)/2
            query_loss=F.binary_cross_entropy(out,expected)
            # A supervised meta-training signal teaches the MLP to rank genuine
            # candidate laws. Labels are NEVER used at model inference.
            true_idx=mask + (0 if sign==1 else (1<<n))
            loglike=-torch.log(weights[true_idx]+1e-12)
            losses.append(query_loss+.14*loglike)
        loss=torch.stack(losses).mean()
        loss.backward()
        optim.step()
        if (step+1)%100==0 or step==0:
            history.append({'step':step+1,'loss':round(float(loss.detach()),6)})
    net.eval()
    if save:
        Path(save).parent.mkdir(parents=True,exist_ok=True)
        net.save(save)
        Path(str(save)+'.train.json').write_text(json.dumps({'seed':seed,'steps':steps,
            'training_law_orders':[1,2,3,4], 'episodes_per_step':12,
            'history':history},indent=2),encoding='utf-8')
    return net,history

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=850)
    p.add_argument('--seed',type=int,default=45001)
    p.add_argument('--out',default='checkpoints/twm_v45_meta.pt')
    args=p.parse_args()
    _,hist=train(args.seed,args.steps,save=args.out)
    print(hist[-4:])
