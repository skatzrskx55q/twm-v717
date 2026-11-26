"""Training-only hard-example mining for relational errors of the frozen parent.

This is a *separate negative/positive research hypothesis*, never a semantic
runtime fixer. Mining uses expert labels only before training. The final heldout
seed ranges are disjoint from mining and checkpoint selection.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from twm_v63.train import make_cases,pack
from twm_v65.scenarios import contrastive_cases
from twm_v63.evaluate import load as load_base,exact_world
from twm_v63.world import PREDICATES
from twm_v63.inference import predict as old_predict
from .model import LocalFactTransition
from .inference import predict

def train(seed=683,parent='checkpoints_v65/joint_mixed_seed654.pt',out='checkpoints_v68'):
    torch.set_num_threads(1);torch.manual_seed(seed);t0=time.perf_counter()
    base=load_base(parent)
    originals=(make_cases(seed+1880000,2500,5,13)+
               contrastive_cases(seed+1890000,300,5,13))
    hard=[];clean=[]
    for sample in originals:
        w,a,l,target,_=sample
        actual=old_predict(base,w,a,l)
        if any(getattr(actual,p)!=getattr(target,p) for p in PREDICATES):hard.append(sample)
        else:clean.append(sample)
    rng=np.random.default_rng(seed)
    # Fixed sampling once, before any gradient updates. Keep 5 clean examples
    # for each rare error, drawn from clean cases; no gold edits at runtime.
    n_anchor=min(len(clean),5*len(hard))
    anchors=[clean[int(i)] for i in rng.choice(len(clean),size=n_anchor,replace=False)]
    samples=hard*5+anchors
    dev=make_cases(seed+1900000,160,5,12)
    dev_pair=contrastive_cases(seed+1910000,45,5,12)
    model=LocalFactTransition(base)
    optimizer=torch.optim.AdamW(model.edge_residual.parameters(),lr=0.00035,weight_decay=0.00008)
    history=[];best=-1
    Path(out).mkdir(parents=True,exist_ok=True)
    for epoch in range(4):
        model.train();shuffled=rng.permutation(len(samples));losses=[]
        for pos in range(0,len(shuffled),32):
            batch=[samples[int(j)] for j in shuffled[pos:pos+32]]
            x,_,idx,extras,y,_,_=pack(batch,seed+1930000+epoch*5000+pos)
            logits=model.edge_logits(x,idx,extras)
            loss=F.cross_entropy(logits,y,weight=torch.tensor([1.8,7.,7.]))
            noop=y==0
            if noop.any():
                margin=logits[noop,1:].logsumexp(-1)-logits[noop,0]
                loss+=0.1*F.softplus(margin).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.edge_residual.parameters(),2.)
            optimizer.step();losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            d=sum(exact_world(predict(model,w,a,l),t) for w,a,l,t,_ in dev)
            p=sum(exact_world(predict(model,w,a,l),t) for w,a,l,t,_ in dev_pair)
        metric=d+p
        record={'epoch':epoch+1,'dev_exact':d,'dev_total':len(dev),'counterfactual_exact':p,
                'counterfactual_total':len(dev_pair),'loss':float(np.mean(losses))}
        history.append(record);print('HARD',seed,record,flush=True)
        if metric>best:
            best=metric
            torch.save({'state_dict':model.state_dict(),'parent':parent,'hidden':64,'seed':seed,
                        'epoch':epoch+1,'kind':'error_mined_local_relation_head'},
                Path(out)/f'hard_seed{seed}.pt')
    summary={'seed':seed,'parent':parent,'generated_cases':len(originals),'relational_error_worlds_mined':len(hard),
       'anchors':len(anchors),'weighted_training_samples':len(samples),
       'history':history,'seconds':round(time.perf_counter()-t0,2)}
    (Path(out)/f'hard_train_seed{seed}.json').write_text(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=683)
    ap.add_argument('--parent',default='checkpoints_v65/joint_mixed_seed654.pt')
    a=ap.parse_args();train(a.seed,a.parent)
