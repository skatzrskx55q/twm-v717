"""Supervised neural guard evidence training. Truth allowed only in labels."""
from __future__ import annotations
import torch,random,copy,time,json,argparse
from torch.nn import functional as F
from pathlib import Path
from .data import generate
from .model import GuardEvidenceNet,guards_evidence,save_guard


def data(n,seed,max_train_guards=3):
    samples=[];rng=random.Random(seed)
    for i in range(n):
        n_guards=1+i%max_train_guards
        ep=generate(seed+i*67,effect_count=1+i%5,
          force_arity=2+i%3,correlated_noise=(i%3==0),n_conditions=n_guards,
          n_failure=rng.choice((3,4,6,8)),n_success=rng.choice((4,5,6,8,12)),
          n_controls=rng.choice((3,5,7)))
        g=guards_evidence(ep.observations)
        truth=set(ep.truth.conditions)
        y=torch.tensor([float(x in truth) for x in g.templates],dtype=torch.float32)
        samples.append((g.features,y,n_guards,truth<=set(g.templates)))
    return samples

@torch.no_grad()
def evaluate(model,samples,threshold):
    model.eval();acc=0;per={}
    for x,y,n,covered in samples:
        pred=(torch.sigmoid(model(x))>=threshold).float()
        good=int(covered and torch.equal(pred,y))
        acc+=good;entry=per.setdefault(str(n),[0,0]);entry[0]+=good;entry[1]+=1
    return {'exact_guard_sets':acc,'worlds':len(samples),
            'accuracy':acc/max(1,len(samples)),'per_condition_count':per}


def train(n=480,epochs=19,seed=316,out='checkpoints/twm_v36_guard.pt'):
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed)
    t0=time.time()
    tr=data(n,810000+seed*1000,3)
    val=data(120,930000+seed*1000,3)
    mdl=GuardEvidenceNet();opt=torch.optim.AdamW(mdl.parameters(),lr=.0018)
    best=-1;best_state=None;best_th=.5;history=[]
    for epoch in range(epochs):
        mdl.train();ids=list(range(len(tr)));random.Random(epoch+seed).shuffle(ids);loss_sum=0
        for j in ids:
            x,y,_,_=tr[j]
            loss=F.binary_cross_entropy_with_logits(mdl(x),y)
            opt.zero_grad();loss.backward();opt.step()
            loss_sum+=loss.detach().item()
        options=[(x/100,evaluate(mdl,val,x/100)) for x in range(25,81,5)]
        threshold,score=max(options,key=lambda v:(v[1]['accuracy'],-abs(v[0]-.5)))
        if score['accuracy']>best:
            best=score['accuracy'];best_th=threshold;best_state=copy.deepcopy(mdl.state_dict())
        history.append({'epoch':epoch+1,'train_loss':round(loss_sum/len(tr),4),
                        'validation_exact':score['accuracy'],'threshold':threshold})
        if epoch==0 or (epoch+1)%5==0:
            print('epoch',epoch+1,'loss',round(loss_sum/len(tr),3),
                 'val',round(score['accuracy'],3),'threshold',threshold,flush=True)
    mdl.load_state_dict(best_state)
    path=Path(out);path.parent.mkdir(parents=True,exist_ok=True)
    save_guard(mdl,path)
    report={'trained_on_guard_counts':[1,2,3], 'unseen_guard_count':4,
           'train_worlds':len(tr),'validation_worlds':len(val),
           'threshold':best_th,'validation':evaluate(mdl,val,best_th),
           'seconds':round(time.time()-t0,2),'history':history,'seed':seed}
    path.with_suffix('.train.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=480)
    ap.add_argument('--epochs',type=int,default=19)
    args=ap.parse_args();print(json.dumps(train(n=args.n,epochs=args.epochs),indent=2))
