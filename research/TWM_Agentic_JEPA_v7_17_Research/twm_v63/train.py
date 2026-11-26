"""Supervised joint training: teacher used ONLY to construct training labels.

Run from repository root: PYTHONPATH=. python -m twm_v63.train --seed 91
Audits use disjoint seeds and are not used for selecting checkpoints.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from twm_v61.scenarios import sample
from twm_v61.world import read_features
from twm_v62.model import ScalarQuantitativeTransition
from .world import JointLaw, REL_MODES, PREDICATES
from .teacher import reference_next
from .inference import pair_arrays,predict
from .model import JointTransition


def make_cases(seed,count,nlo=4,nhi=10,amountlo=1,amounthi=5):
    rng=np.random.default_rng(seed)
    cases=[]
    for _ in range(count):
        w,a,nlaw=sample(rng,nlo,nhi,amountlo,amounthi,rare_names=True)
        law=JointLaw(nlaw,str(rng.choice(REL_MODES)))
        t,event=reference_next(w,a,law)
        cases.append((w,a,law,t,event))
    return cases


def selected_pairs(w,a,law,t,rng):
    n=len(w.stocks)
    roles=(a.actor,a.source,a.destination)
    picks={(i,j,p) for i in roles for j in roles for p in range(3)}
    for p,pred in enumerate(PREDICATES):
        current=getattr(w,pred); after=getattr(t,pred)
        picks.update((i,j,p) for i,j in current.symmetric_difference(after))
        # Keep old unrelated facts as hard negatives for accidental removals.
        picks.update((i,j,p) for i,j in current)
    for _ in range(30):
        picks.add((int(rng.integers(n)),int(rng.integers(n)),int(rng.integers(3))))
    return sorted(picks)


def pack(cases,seed):
    rng=np.random.default_rng(seed)
    xs=[];ys=[];idx=[];extras=[];edge_y=[];event_idx=[];events=[];offset=0
    for w,a,law,t,event in cases:
        x=read_features(w,a,law.numeric)
        picks=selected_pairs(w,a,law,t,rng)
        ids,ex,_=pair_arrays(w,a,law,picks)
        labels=[]
        for i,j,p in picks:
            before=(i,j) in getattr(w,PREDICATES[p]);after=(i,j) in getattr(t,PREDICATES[p])
            labels.append(1 if after and not before else 2 if before and not after else 0)
        xs.append(x);ys.append(np.array(t.stocks,dtype=np.float32)-np.array(w.stocks,dtype=np.float32))
        idx.append(ids+offset);extras.append(ex);edge_y.extend(labels)
        event_idx.append(offset+a.actor);events.append(int(event));offset+=len(x)
    X=torch.from_numpy(np.concatenate(xs));Y=torch.from_numpy(np.concatenate(ys))
    I=torch.from_numpy(np.concatenate(idx));E=torch.from_numpy(np.concatenate(extras))
    L=torch.tensor(edge_y,dtype=torch.long);EI=torch.tensor(event_idx,dtype=torch.long)
    EV=torch.tensor(events,dtype=torch.long)
    return X,Y,I,E,L,EI,EV


def train(seed=91,worlds=10500,epochs=9,batch_size=48,out='checkpoints_v63'):
    torch.set_num_threads(2);torch.manual_seed(seed)
    t0=time.time()
    train_cases=make_cases(seed+130000,worlds)
    # This is tuning/early stopping only, not the independent audit.
    valid=make_cases(seed+220000,120,nhi=9)
    model=JointTransition()
    inherited={91:81,92:82,93:83}.get(seed,81)
    parent=torch.load(f'checkpoints_v62/scalar_seed{inherited}.pt',map_location='cpu',weights_only=True)
    model.numeric.load_state_dict(parent['state_dict'])
    opt=torch.optim.AdamW([
        {'params':model.numeric.parameters(),'lr':0.00003},
        {'params':model.edge_head.parameters(),'lr':0.0015}],weight_decay=0.00005)
    Path(out).mkdir(parents=True,exist_ok=True)
    best=-1;history=[]
    rng=np.random.default_rng(seed+88)
    for epoch in range(epochs):
        model.train()
        order=rng.permutation(len(train_cases));running=0.;batches=0
        for start in range(0,len(order),batch_size):
            batch=[train_cases[int(i)] for i in order[start:start+batch_size]]
            x,y,ids,extra,labels,event_idx,events=pack(batch,seed+100000+epoch*20000+start)
            sign,mag=model.numeric_outputs(x)
            gate=model.event_logits(x[event_idx]);edges=model.edge_logits(x,ids,extra)
            classes=(torch.sign(y).long()+1)
            loss=F.cross_entropy(sign,classes,weight=torch.tensor([8.,1.,8.]))
            mask=y!=0
            if mask.any():loss+=0.15*F.smooth_l1_loss(mag[mask],y[mask].abs())
            loss+=0.8*F.cross_entropy(gate,events)
            loss+=2.0*F.cross_entropy(edges,labels,weight=torch.tensor([1.,7.,7.]))
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),4.0)
            opt.step();running+=float(loss.item());batches+=1
        model.eval()
        with torch.no_grad():
            total=len(valid);exact=0;numeric_ok=0;edges_ok=0;rel_changes=0;rel_correct=0
            for w,a,l,t,event in valid:
                p=predict(model,w,a,l)
                nk=p.stocks==t.stocks
                rk=all(getattr(p,k)==getattr(t,k) for k in PREDICATES)
                exact+=int(nk and rk);numeric_ok+=int(nk);edges_ok+=int(rk)
                rel_changes+=int(any(getattr(w,k)!=getattr(t,k) for k in PREDICATES))
                rel_correct+=int(rk and any(getattr(w,k)!=getattr(t,k) for k in PREDICATES))
        rec={'epoch':epoch+1,'train_loss':round(running/max(1,batches),5),
             'val_joint_exact':exact,'val_numeric_exact':numeric_ok,'val_relations_exact':edges_ok,
             'val_relation_changed_exact':rel_correct,'val_relation_changed_count':rel_changes,
             'validation_worlds':total}
        history.append(rec);print(seed,rec,flush=True)
        metric=exact+0.001*numeric_ok
        if metric>best:
            best=metric
            torch.save({'state_dict':model.state_dict(),'width':model.width,'seed':seed,'epoch':epoch+1,
                        'parent_v62_seed':inherited,'training_worlds':worlds,
                        'training_amounts':[1,5], 'architecture':'joint_shared_object_encoder'},
                       Path(out)/f'joint_seed{seed}.pt')
    result={'seed':seed,'worlds':worlds,'epochs':epochs,'parent_v62_seed':inherited,
            'elapsed_s':round(time.time()-t0,2),'validation_seed':seed+220000,
            'history':history,'audit_seeds_reserved':'630000+; 640000+; 650000+'}
    (Path(out)/f'joint_train_seed{seed}.json').write_text(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=91);p.add_argument('--worlds',type=int,default=10500)
    p.add_argument('--epochs',type=int,default=9);p.add_argument('--out',default='checkpoints_v63')
    a=p.parse_args();train(a.seed,a.worlds,a.epochs,out=a.out)
