"""Training-only dense-change replay with matched static-world ablation."""
import argparse,json,random,time
from pathlib import Path
import torch
from torch.nn import functional as F
from twm_v77.world import make_case,reference_joint,reference_transition
from twm_v710.inference import diagnose as parent_diagnose
from .dense_world import teacher_trajectory,dense_template,scheduled_world
from .model import DenseTrajectoryEnergy


def record(model,world):
    a,res,rel,loc=model.features(world)
    wanted=set(reference_joint(world))
    label=sum(1<<j for j,chosen in enumerate(loc) if chosen in wanted)
    return a,res,rel,label


def dense_records(model,seed,episodes=40,length=24,amounts=(1,2),onpolicy=False):
    records=[];stats=dict(worlds=0,teacher_changed=0,invalid_rollout_stops=0,episodes=episodes,onpolicy=onpolicy)
    for i in range(episodes):
        amount=amounts[i%len(amounts)]
        world=dense_template(seed+i,domain=f'v711_{"self" if onpolicy else "teacher"}',amount=amount)
        state=world.state
        for t in range(length):
            current=scheduled_world(world,state,t)
            expected=reference_transition(current)
            records.append(record(model,current))
            stats['teacher_changed']+=int(expected[0]!=state)
            stats['worlds']+=1
            if onpolicy:
                pred=parent_diagnose(model.parent,current)
                if pred[2]['invalid_numeric']:
                    stats['invalid_rollout_stops']+=1
                    break
                state=pred[0]
            else:
                state=expected[0]
    return records,stats


def static_records(model,seed,count=600):
    out=[]
    scenarios=('compatible','resource_conflict','relation_conflict','mixed','none','ordinary')
    for i in range(count):
        w=make_case(seed+i,scenarios[i%len(scenarios)],n=7,laws=4,domain='v711_static')
        out.append(record(model,w))
    return out


def train(seed=811,steps=480,episodes=45,length=24,lr=.0015,
          parent_path='checkpoints_v710/checkpoint_801.pt',mode='dense',out='checkpoints_v711'):
    if mode not in ('dense','control'):raise ValueError(mode)
    t0=time.monotonic();torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed)
    model=DenseTrajectoryEnergy(parent_path);rng=random.Random(seed*13)
    if mode=='dense':
        main,distribution=dense_records(model,seed*10000,episodes,length)
        self_data,distribution_onpolicy=dense_records(model,seed*10000+2000,max(8,episodes//3),length,onpolicy=True)
        legacy=static_records(model,seed*10000+4000,180)
        training=main+self_data+legacy
    else:
        main=static_records(model,seed*10000,episodes*length)
        distribution=dict(worlds=len(main),teacher_changed=None,episodes=None,onpolicy=False)
        distribution_onpolicy=None;training=main
    validation,valstats=dense_records(model,seed*10000+70000,episodes=12,length=18)
    old_validation=static_records(model,seed*10000+100000,120)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=lr,weight_decay=.0002)
    best=-1;best_weights=None;log=[]
    for step in range(steps):
        model.train();optimizer.zero_grad();loss_total=0.
        for j in range(12):
            rec=training[rng.randrange(len(training))]
            base,res,rel,target=rec
            scores=model.energies(base,res,rel)
            loss=F.cross_entropy(scores[None],torch.tensor([target]))
            (loss/12).backward();loss_total+=loss.detach().item()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),3.)
        optimizer.step()
        if step%40==0 or step==steps-1:
            model.eval()
            with torch.no_grad():
                correct=sum(int(int(model.energies(a,r,l).argmax())==y) for a,r,l,y in validation)
                regular=sum(int(int(model.energies(a,r,l).argmax())==y) for a,r,l,y in old_validation)
            log.append(dict(step=step,val_dense_exact=correct,val_dense_total=len(validation),val_static_exact=regular,loss=round(loss_total/12,5)))
            # Primary metric is dense prediction. Do not select on test episodes.
            metric=correct+regular*.10
            if metric>best:
                best=metric;best_weights={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_weights);model.eval()
    output=Path(out);output.mkdir(exist_ok=True,parents=True)
    torch.save(dict(model=model.state_dict(),parent_path=parent_path,width=model.width,
                    seed=seed,mode=mode,steps=steps),output/f'checkpoint_{seed}.pt')
    report=dict(seed=seed,mode=mode,steps=steps,episodes=episodes,length=length,parent_path=parent_path,
        training_count=len(training),training_distribution=distribution,onpolicy_distribution=distribution_onpolicy,
        validation_distribution=valstats,best_validation_score=best,log=log,seconds=round(time.monotonic()-t0,2))
    (output/f'train_{seed}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return model,report

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--seed',type=int,default=811);a.add_argument('--steps',type=int,default=480)
    a.add_argument('--episodes',type=int,default=45);a.add_argument('--length',type=int,default=24)
    a.add_argument('--mode',choices=['dense','control'],default='dense')
    a.add_argument('--parent-path',default='checkpoints_v710/checkpoint_801.pt')
    args=a.parse_args()
    _,report=train(args.seed,args.steps,args.episodes,args.length,parent_path=args.parent_path,mode=args.mode)
    print(args.seed,report['best_validation_score'],report['seconds'])
