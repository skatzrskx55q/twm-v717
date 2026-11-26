"""Supervised training using synthetic data ONLY. CPU reproducible."""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
import torch
from torch import nn
from .data import generate
from .model import ContrastMechanismNet,extract,save
from twm_v34.induce import lift


def examples(start,n,arity_choices=(2,3),seed=37):
    rng=random.Random(seed)
    xs,ys=[],[]
    for i in range(n):
        w=generate(start+i,n_effects=rng.randint(4,9),arity=rng.choice(arity_choices),balance=False)
        observations=w.passive(n=rng.choice([1,2,3]))
        for k in range(rng.randint(0,10)):
            a=rng.random()<.5;c=rng.random()<.5
            observations.append(w.trial(a,c,1000+k))
        rng.shuffle(observations)
        ev=extract(observations,w.context_predicate)
        labels={ (mode,lift(atom,w.action)):law for (mode,atom),law in zip(w.templates,w.mechanisms)}
        for templ,feature in zip(ev.templates,ev.features):
            xs.append(feature);ys.append(labels[templ])
    return torch.stack(xs),torch.tensor(ys,dtype=torch.long)


def train(n=1100,epochs=28,seed=3701,width=48):
    torch.set_num_threads(1);torch.manual_seed(seed)
    tx,ty=examples(11000,n,seed=seed)
    vx,vy=examples(910000,220,arity_choices=(4,),seed=seed+1)
    net=ContrastMechanismNet(width)
    optim=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0003)
    rng=torch.Generator().manual_seed(seed+2)
    curves=[]
    for epoch in range(epochs):
        net.train()
        idx=torch.randperm(len(ty),generator=rng)
        for ids in idx.split(256):
            optim.zero_grad()
            loss=nn.functional.cross_entropy(net(tx[ids]),ty[ids])
            loss.backward();optim.step()
        net.eval()
        with torch.no_grad():
            train_acc=(net(tx).argmax(-1)==ty).float().mean().item()
            valid_acc=(net(vx).argmax(-1)==vy).float().mean().item()
        curves.append({'epoch':epoch+1,'train_acc':round(train_acc,5),'heldout_arity4_acc':round(valid_acc,5)})
    return net,{'training_worlds':n,'validation_worlds':220,'training_objects_arities':[2,3],
                'validation_object_arity':4,'seed':seed,'epochs':epochs,
                'observed_effect_samples_train':len(ty),'observed_effect_samples_valid':len(vy),
                'last':curves[-1],'curve':curves}


def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=1100)
    p.add_argument('--epochs',type=int,default=28)
    p.add_argument('--seed',type=int,default=3701)
    p.add_argument('--out',default='checkpoints/twm_v37_contrast.pt')
    args=p.parse_args()
    net,info=train(args.n,args.epochs,args.seed)
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    save(net,out)
    out.with_suffix('.train.json').write_text(json.dumps(info,indent=2))
    print(json.dumps({'checkpoint':str(out),**info['last']},indent=2))
if __name__=='__main__':main()
