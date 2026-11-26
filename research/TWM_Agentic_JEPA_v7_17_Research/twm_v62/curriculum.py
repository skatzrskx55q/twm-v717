"""Training-only boundary curriculum and student-state aggregation.

The teacher is exclusively used to label training cases. Semantic outcomes
are never computed by this module in the inference call graph.
"""
from dataclasses import replace
import numpy as np
import torch
from torch.nn import functional as F
from twm_v61.scenarios import sample
from twm_v61.world import NumericAction,NumericLaw,OPS
from twm_v61.teacher import transition
from .inference import predict
from .train import make_cases,from_cases
from .evaluate import load


def boundary_cases(seed, count):
    rng=np.random.default_rng(seed)
    result=[]
    for _ in range(count):
        w,a,l=sample(rng,5,17,1,5,rare_names=True)
        # Training-only intervention on raw state variables, not an inference
        # feature or manually inserted acceptance signal.
        capacities=list(w.capacities);stocks=list(w.stocks)
        source=a.source;target=a.destination;amount=a.amount
        if a.op in ('consume','transfer'):
            candidate=amount+int(rng.choice([-1,0,1]))
            stocks[source]=max(0,min(capacities[source],candidate))
        if a.op in ('transfer','produce'):
            headroom=amount+int(rng.choice([-1,0,1]))
            stocks[target]=max(0,min(capacities[target],capacities[target]-headroom))
        w=replace(w,stocks=tuple(stocks))
        result.append((w,a,l))
    return result


def student_cases(model, seed, episodes=120, horizon=25):
    rng=np.random.default_rng(seed)
    cases=[];invalid_count=0
    for _ in range(episodes):
        world,_,_=sample(rng,8,17,1,5)
        for t in range(horizon):
            n=len(world.stocks)
            actor,src,dst=(int(z) for z in rng.choice(n,3,replace=False))
            action=NumericAction(actor,src,dst,int(rng.integers(1,6)),str(rng.choice(OPS)))
            law=NumericLaw(*map(bool,rng.integers(0,2,size=3)))
            cases.append((world,action,law))
            try:
                nxt=predict(model,world,action,law)
            except ValueError:
                invalid_count+=1;break
            if any(s<0 or s>cap for s,cap in zip(nxt.stocks,nxt.capacities)):
                invalid_count+=1;break
            world=nxt
    return cases,invalid_count


def finetune(checkpoint='checkpoints_v62/scalar_seed81.pt',seed=81,epochs=9,
             output='checkpoints_v62/scalar_curriculum_seed81.pt'):
    torch.set_num_threads(2);torch.manual_seed(seed+20000)
    net=load(checkpoint)
    onpolicy,invalid=student_cases(net,seed+120000,episodes=125,horizon=26)
    cases=(boundary_cases(seed+110000,8200)+make_cases(seed+115000,6800,5,0.5)+onpolicy)
    x,y,e=from_cases(cases)
    vx,vy,ve=from_cases(boundary_cases(622119,800)+make_cases(622120,500,5,0.5))
    optim=torch.optim.AdamW(net.parameters(),lr=0.00025,weight_decay=0.0001)
    record=[];best=-1e9
    from pathlib import Path
    for ep in range(epochs):
        net.train();indexes=torch.randperm(len(x));total=0.
        for pos in range(0,len(x),1536):
            idx=indexes[pos:pos+1536]
            sign,mag=net(x[idx]);outcomes=net.outcome_logits(x[idx]);target=torch.sign(y[idx]).long()+1
            loss=F.cross_entropy(sign,target,weight=torch.tensor([8.,1.,8.]))
            m=y[idx]!=0
            if m.any():loss+=0.18*F.smooth_l1_loss(mag[m],y[idx][m].abs())
            loss+=1.2*F.cross_entropy(outcomes,e[idx])
            optim.zero_grad(set_to_none=True);loss.backward();optim.step()
            total+=loss.item()*len(idx)
        net.eval()
        with torch.no_grad():
            sg,mg=net(vx);g=net.outcome_logits(vx).argmax(-1)
            pred=(sg.argmax(-1)-1)*torch.round(mg).long()
            pred=torch.where(g==0,torch.zeros_like(pred),pred)
            exact=(pred==vy).float().mean().item()
            positive=vy!=0
            edit=(pred[positive]==vy[positive]).float().mean().item()
            false=int(((pred!=0)&(~positive)).sum().item())
        score=exact+edit
        rec={'epoch':ep+1,'train_loss':round(total/len(x),6),
             'val_slot_exact':round(exact,6),'val_edit_exact':round(edit,6),'false_edits':false}
        record.append(rec)
        print('curriculum',seed,rec,flush=True)
        if score>best:
            best=score
            torch.save({'state_dict':net.state_dict(),'width':net.width,'seed':seed,
                        'epoch':ep+1,'design':'scalar_signed_magnitude',
                        'training_amount_max':5,'curriculum':True},output)
    report={'seed':seed,'initial_checkpoint':checkpoint,'boundary_training_worlds':8200,
            'additional_training_worlds':6800,'student_training_worlds':len(onpolicy),
            'student_rollout_invalid_episodes':invalid,'epochs':epochs,
            'validation_seed_boundary':622119,'validation_seed_random':622120,
            'heldout_seeds_not_used':'71001,72001,72501,73001,9211-9213',
            'history':record}
    Path(output).with_suffix('.json').write_text(__import__('json').dumps(report,indent=2))
    return report

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=81)
    p.add_argument('--checkpoint',default='checkpoints_v62/scalar_seed81.pt')
    p.add_argument('--output',default='checkpoints_v62/scalar_curriculum_seed81.pt')
    a=p.parse_args();finetune(a.checkpoint,a.seed,output=a.output)
