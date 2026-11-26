"""Only synthetic training observations, NEVER imported by inference."""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
import torch
import torch.nn.functional as F
from .model import MODES,TABLE,MultiFactorNet,save,FEATURE_DIM


def make_data(n:int,seed:int,noise=.035):
    r=random.Random(seed)
    feat=[];labels=[]
    for _ in range(n):
        label=r.randrange(len(TABLE));row=TABLE[label]
        counts=[]
        for i,mode in enumerate(MODES):
            # Variable numbers of observational replicates; always initially
            # at least passive A=C1=C2 samples.
            if i in (0,7):qty=r.randint(1,4)
            else:
                qty=r.choice((0,0,0,1,1,2,3,5))
            hits=sum(int((r.random()>=noise)==bool(row[i])) for __ in range(qty))
            counts.append((hits,qty))
        feat.append([(p+1)/(q+2) for p,q in counts]+[float(q>0) for p,q in counts]+[min(q,6)/6 for p,q in counts])
        labels.append(label)
    return torch.tensor(feat,dtype=torch.float32),torch.tensor(labels,dtype=torch.long)


def run(n=20000,epochs=24,seed=3801,width=96,lr=.003,out='checkpoints/twm_v38_multifactor.pt'):
    torch.manual_seed(seed);torch.set_num_threads(1)
    X,y=make_data(n,seed);V,vy=make_data(max(3000,n//6),seed+479)
    model=MultiFactorNet(width);opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0002)
    best=-1;metrics=[];checkpoint=Path(out);checkpoint.parent.mkdir(exist_ok=True,parents=True)
    for epoch in range(epochs):
        model.train();order=torch.randperm(len(X))
        for batch in order.split(512):
            opt.zero_grad();loss=F.cross_entropy(model(X[batch]),y[batch]);loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            logits=model(V);val=float((logits.argmax(-1)==vy).float().mean())
            loss=float(F.cross_entropy(logits,vy))
        if val>best:
            best=val;save(model,checkpoint)
        metrics.append({'epoch':epoch+1,'val_accuracy':val,'val_loss':loss})
        if epoch%4==3 or epoch==epochs-1:print(f'epoch={epoch+1} val_accuracy={val:.4f} loss={loss:.3f}',flush=True)
    report={'seed':seed,'train_effect_examples':n,'validation_effect_examples':len(V),
            'epochs':epochs,'best_validation_accuracy':best,'architecture':'shared 24->96->96->17 network',
            'support':'fixed 17 monotone candidate functions of three binary variables',
            'note':'Partial evidence can be structurally non-identifiable; not all validation labels can be recovered.',
            'history':metrics}
    Path(out+'.train.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps({k:v for k,v in report.items() if k!='history'},ensure_ascii=False))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=20000)
    p.add_argument('--epochs',type=int,default=24);p.add_argument('--seed',type=int,default=3801)
    p.add_argument('--out',default='checkpoints/twm_v38_multifactor.pt');a=p.parse_args()
    run(a.n,a.epochs,a.seed,out=a.out)
