"""Diverse-schedule training; reference oracle ONLY here and evaluation.

Schedule selection independent of both teacher and network state. Initial
v7.11 weights are trainable while its frozen v7.10 parent stays frozen.
"""
import argparse,random,time,json
from dataclasses import replace
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v77.world import reference_joint,reference_transition
from twm_v711.dense_world import dense_template
from twm_v711.inference import diagnose as baseline_diagnose
from twm_v711.train import static_records
from .schedules import scheduled_world,TRAIN_SCHEDULES
from .model import ScheduleRobustEnergy

def record(m,world):
    base,res,rel,loc=m.features(world)
    correct=set(reference_joint(world))
    label=sum(1<<j for j,item in enumerate(loc) if item in correct)
    return base,res,rel,label

def collect(m,seed,episodes=28,length=24,schedules=TRAIN_SCHEDULES,
            amounts=(1,2,3),self_rollout=False):
    records=[];stats=dict(episodes=0,examples=0,teacher_changed=0,invalid_rollout_stops=0,
                          by_schedule={key:dict(examples=0,teacher_changed=0) for key in schedules})
    for i in range(episodes):
        schedule=schedules[i%len(schedules)]
        amount=amounts[(i//len(schedules))%len(amounts)]
        world=dense_template(seed+i,domain=f'v712_{"model" if self_rollout else "true"}',amount=amount)
        state=world.state;stats['episodes']+=1
        for tick in range(length):
            current=scheduled_world(world,state,tick,schedule)
            expected=reference_transition(current)
            records.append(record(m,current))
            changed=int(expected[0]!=state)
            stats['teacher_changed']+=changed;stats['by_schedule'][schedule]['teacher_changed']+=changed
            stats['by_schedule'][schedule]['examples']+=1
            if self_rollout:
                prediction=baseline_diagnose(m.backbone,current)
                if prediction[2]['invalid_numeric']:
                    stats['invalid_rollout_stops']+=1;break
                state=prediction[0]
            else:state=expected[0]
    stats['examples']=len(records)
    return records,stats

def boundary_records(model,seed,episodes=32,length=28):
    """Training-only counterfactual *valid states*, particularly near capacities.

    No model or oracle output is repaired. Every such state is a separately
    declared starting state and oracle computes its next-state label.
    """
    rng=random.Random(seed*13);rows=[];stats=dict(examples=0,changed_examples=0)
    for i in range(episodes):
        sched=('scrambled','crossmix','standard')[i%3]
        amount=(1,2,3)[(i//3)%3]
        template=dense_template(seed+i,domain='v712_boundary',amount=amount)
        state=template.state
        for tick in range(length):
            active=scheduled_world(template,state,tick,sched)
            stocks=list(state.stocks)
            # Change 1..3 stocks, but never outside [0,capacity].
            for k in rng.sample(range(len(stocks)),rng.randrange(1,4)):
                cap=state.capacities[k]
                stocks[k]=rng.choice((0,1,amount,min(cap,amount+1),max(0,cap-amount),cap-1,cap))
            altered=replace(active,state=replace(state,stocks=tuple(stocks)))
            rows.append(record(model,altered));stats['examples']+=1
            stats['changed_examples']+=int(reference_transition(altered)[0]!=altered.state)
            state=reference_transition(active)[0]
    return rows,stats


def train(seed=821,steps=260,episodes=28,length=24,lr=.0007,
          parent_path='checkpoints_v711/checkpoint_811.pt',mode='diverse',out='checkpoints_v712'):
    assert mode in ('diverse','control','hard')
    start=time.monotonic();torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed)
    m=ScheduleRobustEnergy(parent_path);rng=random.Random(seed*177)
    schedules=(('scrambled','crossmix','scrambled','standard','phase') if mode=='hard' else TRAIN_SCHEDULES) if mode!='control' else ('standard',)
    main,main_stats=collect(m,seed*4000,episodes,length,schedules)
    self_data,self_stats=collect(m,seed*4000+1500,max(6,episodes//3),length,schedules,self_rollout=True)
    training=main+self_data
    if mode in ('diverse','hard'):
        # Keep regular history and independent-world transfer from collapsing.
        historical,_=collect(m,seed*4000+3600,8,18,('standard',))
        training+=historical
    boundary_stats=None
    if mode=='hard':
        boundary,boundary_stats=boundary_records(m,seed*4000+13000,episodes=max(12,episodes),length=max(18,length))
        training+=boundary
    # Validation scripts are not test scripts and are never used for reporting.
    valid_regular,_=collect(m,seed*4000+53000,8,16,('standard','phase'))
    valid_shuffled,_=collect(m,seed*4000+62000,8,16,('scrambled','crossmix'))
    params=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([
      {'params':list(m.backbone.resource_layer.parameters())+list(m.backbone.relation_layer.parameters())+list(m.backbone.readout.parameters()),'lr':lr*.45},
      {'params':list(m.extra.parameters())+[m.scale],'lr':lr}],weight_decay=.0002)
    best=-1;best_weights=None;logs=[];hard_positions=[]
    for step in range(steps):
        if mode=='hard' and (step==0 or step%100==0):
            m.eval()
            # Recompute hard negative pool on TRAINING records only.
            hard_positions=[]
            with torch.no_grad():
                for idx in rng.sample(range(len(training)),min(200,len(training))):
                    a,r,l,y=training[idx]
                    if int(m.energies(a,r,l).argmax())!=y:hard_positions.append(idx)
        m.train();opt.zero_grad();loss_num=0
        for _ in range(10):
            if hard_positions and rng.random()<.50:
                idx=rng.choice(hard_positions)
            else:idx=rng.randrange(len(training))
            a,r,rel,y=training[idx]
            scores=m.energies(a,r,rel)
            loss=F.cross_entropy(scores[None],torch.tensor([y]))
            (loss/10).backward();loss_num+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params,4.)
        opt.step()
        if step%30==0 or step==steps-1:
            m.eval()
            with torch.no_grad():
                val_a=sum(int(int(m.energies(a,r,l).argmax())==y) for a,r,l,y in valid_regular)
                val_b=sum(int(int(m.energies(a,r,l).argmax())==y) for a,r,l,y in valid_shuffled)
            logs.append(dict(step=step,regular_exact=val_a,regular_total=len(valid_regular),
                mixed_exact=val_b,mixed_total=len(valid_shuffled),loss=round(loss_num/10,5)))
            metric=val_b+val_a*.65
            if metric>best:
                best=metric;best_weights={k:v.detach().clone() for k,v in m.state_dict().items()}
    m.load_state_dict(best_weights);m.eval()
    dest=Path(out);dest.mkdir(exist_ok=True,parents=True)
    torch.save(dict(model=m.state_dict(),parent_path=parent_path,width=m.width,
        mode=mode,seed=seed,steps=steps),dest/f'checkpoint_{seed}.pt')
    report=dict(seed=seed,mode=mode,parent_path=parent_path,steps=steps,episodes=episodes,
        length=length,train_cases=len(training),main=main_stats,self_rollout=self_stats,boundary=boundary_stats,
        validation_best_score=best,validation_logs=logs,seconds=round(time.monotonic()-start,2),
        train_schedules=schedules)
    (dest/f'train_{seed}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return m,report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=821);p.add_argument('--steps',type=int,default=260)
    p.add_argument('--episodes',type=int,default=28);p.add_argument('--length',type=int,default=24)
    p.add_argument('--parent-path',default='checkpoints_v711/checkpoint_811.pt')
    p.add_argument('--mode',choices=['diverse','control','hard'],default='diverse')
    a=p.parse_args();_,rep=train(a.seed,a.steps,a.episodes,a.length,parent_path=a.parent_path,mode=a.mode)
    print('trained',rep['seed'],rep['mode'],rep['seconds'],rep['validation_best_score'])
