"""Diagnostic sequence-distribution fine-tune. Gold teacher is TRAINING ONLY.

Checkpoint selection uses reserved development validation cases, never the audit
worlds from 630000+ or rollout seeds from 660000+.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from twm_v61.scenarios import sample
from twm_v61.world import NumericAction, NumericLaw, OPS
from .world import JointLaw,REL_MODES,PREDICATES
from .teacher import reference_next
from .train import make_cases,pack
from .inference import predict
from .evaluate import load,exact_world


def make_trajectory_cases(seed,count,length=14):
    rng=np.random.default_rng(seed);cases=[]
    while len(cases)<count:
        world,_,_=sample(rng,8,12,1,5)
        for t in range(length):
            n=len(world.stocks)
            actor,source,destination=(int(i) for i in rng.choice(n,3,replace=False))
            action=NumericAction(actor,source,destination,int(rng.integers(1,6)),str(rng.choice(OPS)))
            law=JointLaw(NumericLaw(*[bool(v) for v in (rng.random(3)<[.25,.22,.22])]),
                         str(rng.choice(REL_MODES)))
            next_state,event=reference_next(world,action,law)
            cases.append((world,action,law,next_state,event))
            world=next_state
            if len(cases)>=count:break
    return cases


def train(seed=92,worlds=4500,epochs=4,out='checkpoints_v63'):
    torch.set_num_threads(2);torch.manual_seed(seed+900)
    path=Path(out)/f'joint_seed{seed}.pt';model=load(path)
    rng=np.random.default_rng(seed+70000)
    ordinary=make_cases(seed+880000,worlds//2)
    traj=make_trajectory_cases(seed+890000,worlds-worlds//2)
    cases=ordinary+traj
    val_ordinary=make_cases(seed+920000,90)
    val_traj=make_trajectory_cases(seed+930000,90)
    opt=torch.optim.AdamW([
         {'params':model.numeric.parameters(),'lr':0.000012},
         {'params':model.edge_head.parameters(),'lr':0.00035}],weight_decay=0.00002)
    best=-1;history=[]
    for epoch in range(epochs):
        model.train();seq=rng.permutation(len(cases));train_loss=0.;batches=0
        for start in range(0,len(seq),40):
            batch=[cases[int(i)] for i in seq[start:start+40]]
            x,y,idx,edge_features,labels,event_idx,events=pack(batch,seed+60000+epoch*10000+start)
            signs,mag=model.numeric_outputs(x)
            gate=model.event_logits(x[event_idx]);edge=model.edge_logits(x,idx,edge_features)
            sign_target=torch.sign(y).long()+1
            loss=F.cross_entropy(signs,sign_target,weight=torch.tensor([8.,1.,8.]))
            mask=y!=0
            if mask.any():loss+=0.15*F.smooth_l1_loss(mag[mask],y[mask].abs())
            loss+=0.8*F.cross_entropy(gate,events)
            loss+=2*F.cross_entropy(edge,labels,weight=torch.tensor([1.,7.,7.]))
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),4.)
            opt.step();train_loss+=float(loss.item());batches+=1
        model.eval()
        with torch.no_grad():
            counts=[]
            for v in (val_ordinary,val_traj):
                ex=sum(int(exact_world(predict(model,w,a,l),t)) for w,a,l,t,e in v)
                counts.append(ex)
        rec={'epoch':epoch+1,'ordinary_dev_exact':counts[0], 'trajectory_dev_exact':counts[1],
             'train_loss':round(train_loss/max(1,batches),5)}
        history.append(rec);print('curriculum',rec,flush=True)
        m=sum(counts)
        if m>best:
            best=m
            torch.save({'state_dict':model.state_dict(),'width':model.width,'seed':seed,'epoch':epoch+1,
                        'parent':f'joint_seed{seed}.pt','training_worlds':worlds,
                        'strategy':'teacher_trajectory_distribution'},
                       Path(out)/f'joint_rollout_seed{seed}.pt')
    report={'seed':seed,'epochs':epochs,'worlds':worlds,'history':history,
            'training_trajectories_are_teacher_generated':True,
            'not_on_policy_DAgger':True}
    (Path(out)/f'joint_rollout_train_seed{seed}.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=92)
    p.add_argument('--worlds',type=int,default=4500);p.add_argument('--epochs',type=int,default=4)
    a=p.parse_args();train(a.seed,a.worlds,a.epochs)
