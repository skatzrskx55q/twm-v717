"""Train on original and teacher-generated trajectory states. No heldout cases in training.

Example: PYTHONPATH=. python -m twm_v62.train --seed 81
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from twm_v61.world import NumericAction, NumericLaw, OPS, MAX_AMOUNT, read_features
from twm_v61.scenarios import sample
from twm_v61.teacher import transition
from .model import ScalarQuantitativeTransition


def from_cases(cases):
    xs=[];ys=[];events=[]
    for world, action, law in cases:
        target,event=transition(world,action,law)
        xs.append(read_features(world,action,law))
        ys.append(np.asarray(target.stocks,dtype=np.float32)-np.asarray(world.stocks,dtype=np.float32))
        events.append(np.full(len(world.stocks),int(event),dtype=np.int64))
    return (torch.from_numpy(np.concatenate(xs)),
            torch.from_numpy(np.concatenate(ys)),
            torch.from_numpy(np.concatenate(events)))


def make_cases(seed, count, amount_max=5, trajectory_fraction=0.35):
    rng=np.random.default_rng(seed)
    ordinary=int(count*(1-trajectory_fraction))
    cases=[sample(rng,4,16,1,amount_max,rare_names=True) for _ in range(ordinary)]
    # Rollouts start from a random valid world. Actions change the current world,
    # and only training-time teacher transitions generate targets/current states.
    while len(cases)<count:
        world,_,_=sample(rng,8,16,1,amount_max)
        for _ in range(18):
            n=len(world.stocks)
            act,src,dst=(int(z) for z in rng.choice(n,3,replace=False))
            op=str(rng.choice(OPS));amount=int(rng.integers(1,amount_max+1))
            law=NumericLaw(*[bool(x) for x in rng.integers(0,2,size=3)])
            action=NumericAction(act,src,dst,amount,op)
            cases.append((world,action,law))
            world,_=transition(world,action,law)
            if len(cases)>=count:break
    return cases


def train(seed=81,worlds=34000,epochs=18,out='checkpoints_v62',warm=None,
          trajectory_fraction=0.35):
    torch.set_num_threads(2);torch.manual_seed(seed)
    t0=time.time()
    x,y,e=from_cases(make_cases(seed+9000,worlds,5,trajectory_fraction))
    vx,vy,ve=from_cases(make_cases(620000,1300,5,0.5))
    net=ScalarQuantitativeTransition()
    opt=torch.optim.AdamW(net.parameters(),lr=0.001,weight_decay=0.0001)
    best=-1e9;logs=[]
    for epoch in range(epochs):
        net.train();idx=torch.randperm(len(x))
        running=0
        for offset in range(0,len(x),2048):
            ids=idx[offset:offset+2048]
            sign_logits, magnitude=net(x[ids]);g=net.outcome_logits(x[ids])
            targets=torch.sign(y[ids]).long()+1
            # Positive edits are much less frequent than no-op across slots.
            weights=torch.tensor([8.,1.,8.])
            loss=F.cross_entropy(sign_logits,targets,weight=weights)
            mask=y[ids]!=0
            if mask.any():
                loss+=0.15*F.smooth_l1_loss(magnitude[mask],y[ids][mask].abs())
            loss+=0.8*F.cross_entropy(g,e[ids])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            running+=float(loss.item())*len(ids)
        net.eval()
        with torch.no_grad():
            sign,mag=net(vx); gate=net.outcome_logits(vx).argmax(-1)
            pred=(sign.argmax(-1)-1)*torch.round(mag).long()
            pred=torch.where(gate==0,torch.zeros_like(pred),pred)
            mae=(pred.float()-vy).abs().mean().item()
            exact=(pred==vy).float().mean().item()
            changed=vy!=0
            edit_acc=(pred[changed]==vy[changed]).float().mean().item()
            false=int(((pred!=0)&(~changed)).sum().item())
            gate_acc=(gate==ve).float().mean().item()
            metric=exact+edit_acc-0.015*mae
        rec={'epoch':epoch+1,'train_loss':round(running/len(x),5),'val_slot_exact':round(exact,6),
             'val_edit_exact':round(edit_acc,6),'val_gate':round(gate_acc,6),
             'val_mae':round(mae,6),'false_edits':false}
        logs.append(rec)
        if metric>best:
            best=metric
            Path(out).mkdir(parents=True,exist_ok=True)
            torch.save({'state_dict':net.state_dict(),'width':net.width,'seed':seed,
                        'epoch':epoch+1,'design':'scalar_signed_magnitude','training_amount_max':5},
                       Path(out)/f'scalar_seed{seed}.pt')
        print(seed,rec,flush=True)
    report={'seed':seed,'training_worlds':worlds,'epochs':epochs,
            'teacher_trajectory_fraction':trajectory_fraction,
            'heldout_reservation':'72001+,73001+,9211+; never used in training',
            'elapsed_s':round(time.time()-t0,3),'history':logs}
    Path(out,f'train_scalar_seed{seed}.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=81)
    p.add_argument('--worlds',type=int,default=34000);p.add_argument('--epochs',type=int,default=18)
    p.add_argument('--out',default='checkpoints_v62')
    args=p.parse_args();train(args.seed,args.worlds,args.epochs,args.out)
