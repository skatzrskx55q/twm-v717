"""Training-only synthetic truth tables. NOT imported from inference.

The new unseen XOR/XNOR truth tables are EXCLUDED from ALL v4.0 training.
The trained network receives observation frequencies, not ground-truth law IDs.
"""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v38.model import MODES,TABLE as CATALOG
from .model import OpenLawNet,save

XOR=tuple(int(a ^ b ^ c) for a,b,c in MODES)
XNOR=tuple(1-x for x in XOR)
CATALOG=set(CATALOG)
ALL=tuple(tuple((mask>>i)&1 for i in range(8)) for mask in range(256))
UNKNOWN=tuple(t for t in ALL if t not in CATALOG and t not in (XOR,XNOR))


def batch(seed,n=28000):
    r=random.Random(seed)
    records=[];laws=[];mismatches=[];observed=[]
    for k in range(n):
        law=r.choice(tuple(sorted(CATALOG))) if k%3==0 else r.choice(UNKNOWN)
        # 2..8 observed intervention patterns, random repeats from 1..3.
        covered=r.sample(range(8),r.randint(2,8))
        cnt=[[0,0] for _ in range(8)]
        for j in covered:
            for _ in range(r.randint(1,3)):
                y=law[j] # no observation noise in core supervised train
                cnt[j][1]+=1;cnt[j][0]+=y
        features=[[(p/total if total else .5),float(total>0),min(total,6)/6] for p,total in cnt]
        compatible=any(all((row[i]==law[i]) for i in covered) for row in CATALOG)
        records.append(features)
        laws.append(list(law))
        mismatches.append(float(not compatible))
        observed.append([float(total>0) for _,total in cnt])
    return (torch.tensor(records,dtype=torch.float32),
            torch.tensor(laws,dtype=torch.float32),
            torch.tensor(mismatches,dtype=torch.float32),
            torch.tensor(observed,dtype=torch.float32))


def evaluate(net,seed,n=2000):
    x,y,flag,coverage=batch(seed,n)
    with torch.no_grad():
        effect,novel=net(x)
        pred=(effect.sigmoid()>=.5).float()
        covered=coverage.bool()
        return {'observed_cell_accuracy':float((pred[covered]==y[covered]).float().mean()),
                'unobserved_cell_accuracy':float((pred[~covered]==y[~covered]).float().mean()),
                'catalog_conflict_accuracy':float(((novel.sigmoid()>=.5).float()==flag).float().mean()),
                'examples':n}


def train(n=28000,epochs=22,seed=4001,width=128,out='checkpoints/twm_v40_open_law.pt'):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x,y,flag,covered=batch(seed,n)
    net=OpenLawNet(width)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=0.0001)
    hist=[]
    for epoch in range(epochs):
        idx=torch.randperm(n)
        net.train();acc=0.;batches=0
        for ids in idx.split(512):
            logits,novel=net(x[ids]);mask=covered[ids]
            loss_effect=F.binary_cross_entropy_with_logits(logits,y[ids],reduction='none')
            loss=(loss_effect*(1+5*mask)).mean()+.5*F.binary_cross_entropy_with_logits(novel,flag[ids])
            opt.zero_grad();loss.backward();opt.step()
            acc+=float(loss.detach());batches+=1
        if epoch%4==0 or epoch==epochs-1:
            score=evaluate(net,seed+777,2000)
            line={'epoch':epoch+1,'loss':round(acc/batches,5),**score}
            hist.append(line);print(line,flush=True)
    net.eval();Path(out).parent.mkdir(parents=True,exist_ok=True)
    save(net,out)
    path=Path(str(out)+'.train.json')
    path.write_text(json.dumps({'seed':seed,'train_examples':n,'epochs':epochs,
                                'excluded_test_laws':['xor3','xnor3'],
                                'heldout_seed':seed+777,'history':hist},indent=2),encoding='utf-8')
    return net,hist

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=28000);p.add_argument('--epochs',type=int,default=22)
    p.add_argument('--seed',type=int,default=4001);p.add_argument('--out',default='checkpoints/twm_v40_open_law.pt')
    a=p.parse_args();train(n=a.n,epochs=a.epochs,seed=a.seed,out=a.out)
