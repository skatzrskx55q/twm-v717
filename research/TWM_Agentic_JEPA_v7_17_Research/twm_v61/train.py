"""Train quantitative transition exclusively on labels from a separate teacher.
Usage: PYTHONPATH=. OMP_NUM_THREADS=1 python -m twm_v61.train --seed 61
"""
import os, argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .scenarios import xy
from .model import QuantitativeTransition, GatedQuantitativeTransition
from .world import MAX_AMOUNT


def train(seed=61,worlds=28000,epochs=18,width=128,batch=2048,out='checkpoints_v61',gated=False):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed+1000)
    x,y,e=xy(rng,worlds)
    vx,vy,ve=xy(np.random.default_rng(99001),1300)
    x=torch.from_numpy(x);y=torch.from_numpy(y);e=torch.from_numpy(e)
    vx=torch.from_numpy(vx);vy=torch.from_numpy(vy);ve=torch.from_numpy(ve)
    model=GatedQuantitativeTransition(width) if gated else QuantitativeTransition(width)
    optim=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.0001)
    weights=torch.full((2*MAX_AMOUNT+1,),7.,dtype=torch.float32)
    weights[MAX_AMOUNT]=1.
    t0=time.time()
    best=-1.; logs=[]
    for ep in range(epochs):
        model.train(); idx=torch.randperm(x.shape[0]);loss_total=0.
        for k in range(0,len(idx),batch):
            ix=idx[k:k+batch]; logits=model(x[ix]); loss=F.cross_entropy(logits,y[ix],weight=weights)
            if gated:
                event_logits=model.outcome_logits(x[ix])
                loss+=0.8*F.cross_entropy(event_logits,e[ix])
            optim.zero_grad(set_to_none=True);loss.backward();optim.step()
            loss_total+=loss.item()*len(ix)
        model.eval()
        with torch.no_grad():
            guesses=[]
            for i in range(0,len(vx),8192):guesses.append(model(vx[i:i+8192]).argmax(-1))
            guess=torch.cat(guesses)
            if gated:
                outcomes=torch.cat([model.outcome_logits(vx[i:i+8192]).argmax(-1) for i in range(0,len(vx),8192)])
                guess=torch.where(outcomes==0,torch.full_like(guess,MAX_AMOUNT),guess)
            y_accuracy=(guess==vy).float().mean().item()
            positive=vy!=MAX_AMOUNT
            delta_recall=(guess[positive]==vy[positive]).float().mean().item()
            false_edit=((guess!=MAX_AMOUNT)&(vy==MAX_AMOUNT)).sum().item()
        rec={'epoch':ep+1,'train_loss':round(loss_total/len(x),6),
             'val_slot_accuracy':round(y_accuracy,6), 'val_edit_accuracy':round(delta_recall,6),
             'val_false_edits':int(false_edit)}
        logs.append(rec)
        print(seed,rec,flush=True)
        # selection metric solely on training-era validation, NOT held-out sets.
        score=0.5*y_accuracy+0.5*delta_recall
        if score>best:
            best=score
            out_path=Path(out);out_path.mkdir(exist_ok=True,parents=True)
            torch.save({'state_dict':model.state_dict(),'width':width,'seed':seed,'epoch':ep+1,'gated':gated},out_path/f'quant_{"gated_" if gated else ""}seed{seed}.pt')
    result={'gated':gated,'seed':seed,'training_worlds':worlds,'training_slots':len(x), 'epochs':epochs,
            'validation_worlds':1300,'validation_seed':99001,'elapsed_s':round(time.time()-t0,2),
            'best_validation_combined_score':best,'last':logs[-1],'history':logs}
    Path(out,f'train_{"gated_" if gated else ""}seed{seed}.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=61)
    p.add_argument('--worlds',type=int,default=28000);p.add_argument('--epochs',type=int,default=18)
    p.add_argument('--out',default='checkpoints_v61')
    p.add_argument('--gated',action='store_true')
    a=p.parse_args();train(a.seed,a.worlds,a.epochs,out=a.out,gated=a.gated)
