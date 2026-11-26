"""First-error-focused supervised contrastive training; oracle used ONLY here.

Every hard state is a *prefix-correct* state from an uncorrected autonomous
rollout; source checkpoint predicts from its own previous state. The reference
teacher is used for labels and for comparing prefixes, never for inference.
"""
import argparse,random,json,time
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v77.world import reference_joint,reference_transition,write_joint
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from .model import FirstErrorRanker
from twm_v78.model import binary_masks

def record(model,world,hard=False):
    base,res,rel,x,p,prior,loc=model.features(world)
    gold=set(reference_joint(world))
    label=sum(1<<i for i,v in enumerate(loc) if v in gold)
    parent_scores=model.backbone.energies(base,res,rel)
    old_idx=int(parent_scores.argmax())
    chosen_mask=binary_masks(len(loc))[old_idx]
    predicted=tuple(loc[i] for i in range(len(loc)) if chosen_mask[i]>.5)
    return (base,res,rel,x,p,prior,label,old_idx,bool(hard),predicted,tuple(gold))

def mine(model,seed=1700000,episodes=84,length=65,schedules=('scrambled','crossmix','phase'),amounts=(1,2,3)):
    anchors=[];hards=[];stats={'episodes':episodes,'first_errors':0,'anchor_states':0,'hard_states':0,
                              'omissions':0,'extras':0,'first_steps':[],'schedules':list(schedules)}
    for ep in range(episodes):
        amount=amounts[ep%len(amounts)]
        schedule=schedules[(ep//len(amounts))%len(schedules)]
        template=dense_template(seed+ep*53,'v714_training',amount)
        state=template.state
        for tick in range(length):
            world=scheduled_world(template,state,tick,schedule)
            row=record(model,world)
            truth=write_joint(world,row[10])[:2]
            predicted=row[9]
            next_state,yes,diag=write_joint(world,predicted)
            wrong=(next_state,yes)!=truth or diag['opposed_relations']>0
            if wrong:
                hards.append((row[:8]+(True,)+row[9:]))
                gold=set(row[10]);pr=set(predicted)
                stats['omissions']+=bool(gold-pr)
                stats['extras']+=bool(pr-gold)
                stats['first_errors']+=1;stats['first_steps'].append(tick+1)
                # The wrong state is kept as a separate hard input if physical:
                # it is NOT substituted into the ground-truth trajectory.
                if not diag['invalid_numeric']:
                    next_world=scheduled_world(template,next_state,tick+1,schedule)
                    hards.append(record(model,next_world,True))
                break
            if tick in (0,1) or tick%15==0:
                anchors.append(row)
            state=next_state
    stats['anchor_states']=len(anchors);stats['hard_states']=len(hards)
    return hards,anchors,stats

def exact(model,rows):
    with torch.no_grad():
        return sum(int(int(model.energies(*r[:6]).argmax())==r[6]) for r in rows)

def fit(seed=841,mode='first_error',steps=100,episodes=32,length=40,lr=.0008,
        parent_path='checkpoints_v711/checkpoint_811.pt',out='checkpoints_v714'):
    t0=time.monotonic();torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed)
    model=FirstErrorRanker(parent_path=parent_path)
    hard,anchor,meta=mine(model,seed*4000,episodes,length)
    val_h,val_a,val_meta=mine(model,seed*4000+160000,episodes=12,length=38)
    rng=random.Random(seed*11)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=lr,weight_decay=.0001)
    best=-1;best_weights={k:v.detach().clone() for k,v in model.state_dict().items()};logs=[]
    for step in range(steps):
        model.train();opt.zero_grad();loss_sum=0
        for j in range(4):
            if mode=='first_error' and hard and rng.random()<.72:
                row=rng.choice(hard)
            else:
                row=rng.choice(anchor)
            scores=model.energies(*row[:6]);label=row[6];prev=row[7]
            loss=F.cross_entropy(scores.unsqueeze(0),torch.tensor([label]))
            if mode=='first_error' and row[8] and label!=prev:
                # Explicitly rank the true complete subset above the subset
                # that caused the earliest autonomous divergence.
                loss=loss+.7*F.softplus(scores[prev]-scores[label]+.7)
            (loss/4).backward();loss_sum+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),2.5)
        opt.step()
        if step%20==0 or step==steps-1:
            model.eval();vh=exact(model,val_h);va=exact(model,val_a)
            # Prioritize first-error recovery but protect familiar transitions.
            metric=vh+va*.20
            logs.append(dict(step=step,val_hard=vh,val_hard_total=len(val_h),
                 val_anchor=va,val_anchor_total=len(val_a),loss=round(loss_sum/4,4)))
            if metric>best:
                best=metric;best_weights={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_weights);model.eval()
    dest=Path(out);dest.mkdir(exist_ok=True,parents=True)
    torch.save(dict(model=model.state_dict(),parent_path=parent_path,width=model.width,
       seed=seed,mode=mode,steps=steps),dest/f'checkpoint_{seed}.pt')
    report=dict(seed=seed,mode=mode,steps=steps,episodes=episodes,length=length,
      parent_path=parent_path,training=meta,validation_data=val_meta,
      validation=logs,best_validation_metric=best,seconds=round(time.monotonic()-t0,1))
    (dest/f'train_{seed}.json').write_text(json.dumps(report,indent=2))
    return model,report

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,default=841)
    a.add_argument('--mode',choices=['first_error','control'],default='first_error')
    a.add_argument('--steps',type=int,default=100);a.add_argument('--episodes',type=int,default=32)
    a.add_argument('--parent-path',default='checkpoints_v711/checkpoint_811.pt')
    p=a.parse_args();_,r=fit(p.seed,p.mode,p.steps,p.episodes,parent_path=p.parent_path)
    print(json.dumps({k:v for k,v in r.items() if k not in ('validation',)},indent=2),flush=True)
