"""Training-only fact-local residual experiment; no evaluator seeds in training.

The oracle creates labels; inference does not call it. Mixed training includes
counterfactual paired laws and neural-model-visited states. Base is frozen to
isolate the effect of learning local fact edits from numeric/event changes.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from twm_v63.evaluate import load as load_base,exact_world
from twm_v63.train import make_cases,pack
from twm_v65.scenarios import contrastive_cases
from twm_v64.onpolicy import collect
from twm_v66.train import boundary_cases
from .model import LocalFactTransition
from .inference import predict

def train(seed=681,parent='checkpoints_v65/joint_mixed_seed654.pt',ordinary=450,pairs=160,onpolicy=300,
          boundary=180,epochs=3,out='checkpoints_v68'):
    torch.set_num_threads(1);torch.manual_seed(seed);start=time.perf_counter()
    baseline=load_base(parent)
    visited, stats=collect(baseline,seed=seed+1680000,target=onpolicy,horizon=12,positive_sampling=True)
    hard,_=boundary_cases(seed+1690000,boundary)
    train_cases=(make_cases(seed+1650000,ordinary,5,12)+
                 contrastive_cases(seed+1660000,pairs)+hard+visited)
    dev=make_cases(seed+1700000,100,5,13)
    dev_pair=contrastive_cases(seed+1710000,30,5,13)
    model=LocalFactTransition(baseline)
    optim=torch.optim.AdamW(model.edge_residual.parameters(),lr=0.00035,weight_decay=0.00003)
    rng=np.random.default_rng(seed);history=[];best=-1
    Path(out).mkdir(parents=True,exist_ok=True)
    for ep in range(epochs):
        model.train();losses=[]
        perm=rng.permutation(len(train_cases))
        for k in range(0,len(perm),32):
            batch=[train_cases[int(i)] for i in perm[k:k+32]]
            x,_,idx,extra,y,ei,events=pack(batch,seed+1720000+ep*10000+k)
            logits=model.edge_logits(x,idx,extra)
            # A carefully measured cost on wrong preservation vs. false edits.
            cross=F.cross_entropy(logits,y,weight=torch.tensor([2.,6.,6.]))
            # Extra loss on false edits when the true action for that fact is keep.
            noop=y==0
            false_edit=logits[noop,1:].logsumexp(-1)-logits[noop,0] if noop.any() else logits.new_zeros(0)
            conserve=F.softplus(false_edit).mean() if noop.any() else logits.sum()*0
            with torch.no_grad():
                baseline_logits=model.base.edge_logits(x,idx,extra)
            correction=(logits-baseline_logits).square().mean()
            loss=cross+0.12*conserve+0.004*correction
            optim.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.edge_residual.parameters(),2.)
            optim.step();losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            d=sum(exact_world(predict(model,w,a,l),t) for w,a,l,t,_ in dev)
            p=sum(exact_world(predict(model,w,a,l),t) for w,a,l,t,_ in dev_pair)
        rec={'epoch':ep+1,'mean_loss':round(float(np.mean(losses)),6),
             'dev_ordinary':d,'dev_ordinary_total':len(dev),
             'dev_paired':p,'dev_paired_total':len(dev_pair)}
        history.append(rec);print('V68',seed,rec,flush=True)
        metric=d+p
        if metric>best:
            best=metric
            torch.save({'state_dict':model.state_dict(),'seed':seed,'parent':parent,'hidden':64,
                        'epoch':ep+1,'train_kind':'address_local_residual_with_preservation_loss'},
                       Path(out)/f'local_seed{seed}.pt')
    summary={'seed':seed,'parent':parent,'training_counts':{'ordinary':ordinary,'paired_base_worlds':pairs,
           'boundary':boundary,'onpolicy':onpolicy},'onpolicy_stats':stats,'epochs':epochs,
           'selection':'dev ordinary + dev counterfactual; no heldout rollouts in selection',
           'history':history,'seconds':round(time.perf_counter()-start,2)}
    (Path(out)/f'train_seed{seed}.json').write_text(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=681)
    p.add_argument('--parent',default='checkpoints_v65/joint_mixed_seed654.pt')
    p.add_argument('--ordinary',type=int,default=450);p.add_argument('--pairs',type=int,default=160)
    p.add_argument('--onpolicy',type=int,default=300);p.add_argument('--boundary',type=int,default=180)
    p.add_argument('--epochs',type=int,default=3)
    a=p.parse_args();train(a.seed,a.parent,a.ordinary,a.pairs,a.onpolicy,a.boundary,a.epochs)
