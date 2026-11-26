"""Training and heldout evaluation ONLY; may use oracle labels here."""
from pathlib import Path
import json
import numpy as np
import torch
from twm_v63.evaluate import load,exact_world
from twm_v63.train import make_cases
from twm_v64.onpolicy import collect
from .train import boundary_cases
from .confidence import FEATURES,extract,RiskHead,RiskEstimator

def gather(model,seed,ordinary=850,boundary=450,visited=400):
    cases=make_cases(seed,ordinary,5,14)
    hard,_=boundary_cases(seed+1000,boundary)
    v,_=collect(model,seed=seed+2000,target=visited,positive_sampling=True,horizon=25)
    groups={'ordinary':cases,'boundary':hard,'model_states':v}
    result={}
    for name,items in groups.items():
        X=[];Y=[]
        for w,a,l,gold,_ in items:
            X.append(extract(model,w,a,l))
            Y.append(int(not exact_world(predict(model,w,a,l),gold)))
        result[name]={'x':np.stack(X),'y':np.array(Y,dtype=np.float32)}
    return result

def roc_auc(y,score):
    y=np.asarray(y).astype(int);s=np.asarray(score)
    npos=y.sum(); nneg=len(y)-npos
    if not npos or not nneg:return None
    # Pairwise concordance with tie credit; acceptable for modest heldouts.
    pos=s[y==1];neg=s[y==0]
    return float((pos[:,None]>neg[None,:]).mean()+0.5*(pos[:,None]==neg[None,:]).mean())

def evaluate(estimator,model,groups,coverage=0.8):
    out={}
    for name,data in groups.items():
        X=data['x'];Y=data['y'];scaled=(X-estimator.mean)/estimator.std
        with torch.no_grad():
            risks=torch.sigmoid(estimator.head(torch.from_numpy(scaled))).numpy()
        k=max(1,int(round(coverage*len(Y))))
        indices=np.argsort(risks,kind='stable')[:k]
        out[name]={'count':len(Y),'errors':int(Y.sum()),'error_rate':float(Y.mean()),
                   'roc_auc':roc_auc(Y,risks),'risk_covered80':float(Y[indices].mean()),
                   'coverage':k/len(Y),'errors_covered80':int(Y[indices].sum()),
                   'mean_risk':float(risks.mean()),
                   'mean_confidence_good':float(risks[Y==0].mean()) if np.any(Y==0) else None,
                   'mean_confidence_bad':float(risks[Y==1].mean()) if np.any(Y==1) else None}
    return out

def fit(model_path,seed=666,epochs=120,out='checkpoints_v66/risk_seed666.pt'):
    torch.set_num_threads(1);torch.manual_seed(seed)
    model=load(model_path)
    data=gather(model,seed+1300000)
    X=np.concatenate([z['x'] for z in data.values()]);Y=np.concatenate([z['y'] for z in data.values()])
    means=X.mean(0); stds=X.std(0)+1e-5
    x=torch.from_numpy((X-means)/stds);y=torch.from_numpy(Y)
    split=np.random.default_rng(seed).permutation(len(y));idx=split[:int(0.85*len(y))];val=split[int(0.85*len(y)):]
    head=RiskHead();opt=torch.optim.AdamW(head.parameters(),lr=0.002,weight_decay=0.01)
    # Reweight rare failures in the *training loss*, calibrate bias by actual
    # heldout results separately; output sigmoid is an empirical risk score,
    # not a guaranteed probability.
    p=float(y[idx].sum());q=len(idx)-p
    weight=torch.tensor((q/max(1.,p))**0.5,dtype=torch.float32)
    best=1e12;hist=[]
    for ep in range(epochs):
        head.train();logits=head(x[idx]);raw=torch.nn.functional.binary_cross_entropy_with_logits(logits,y[idx],
              pos_weight=weight)
        opt.zero_grad();raw.backward();opt.step()
        head.eval()
        with torch.no_grad():
            vl=torch.nn.functional.binary_cross_entropy_with_logits(head(x[val]),y[val],pos_weight=weight).item()
        if vl<best:
            best=vl;best_state={k:v.detach().clone() for k,v in head.state_dict().items()};best_epoch=ep+1
        if ep==0 or ep%25==24:hist.append({'epoch':ep+1,'loss':round(float(raw),6),'dev_loss':round(vl,6)})
    head.load_state_dict(best_state)
    result={'seed':seed,'model_checkpoint':model_path,'train_samples':len(idx),'dev_samples':len(val),
        'train_error_count':int(y[idx].sum()),'dev_error_count':int(y[val].sum()),
        'epochs':epochs,'selected_epoch':best_epoch,'best_dev_loss':best,'history':hist,
        'warning':'Sigmoid is an uncalibrated error-risk score, NOT a certified probability'}
    Path(out).parent.mkdir(exist_ok=True,parents=True)
    torch.save({'state_dict':head.state_dict(),'mean':means.tolist(),'std':stds.tolist(),
        'features':FEATURES,'seed':seed,'target_model':model_path,'selected_epoch':best_epoch},out)
    with open(str(Path(out).with_suffix('.json')),'w') as f:json.dump(result,f,indent=2)
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--model',default='checkpoints_v65/joint_mixed_seed654.pt');p.add_argument('--seed',type=int,default=666);p.add_argument('--epochs',type=int,default=120);a=p.parse_args()
    print(fit(a.model,a.seed,a.epochs),flush=True)
