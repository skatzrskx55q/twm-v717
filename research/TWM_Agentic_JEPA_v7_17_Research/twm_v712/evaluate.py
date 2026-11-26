"""Held-out teacher evaluation. Never imported by neural inference."""
import argparse,json
from pathlib import Path
import torch
from twm_v77.world import reference_transition
from twm_v711.dense_world import dense_template
from twm_v711.inference import diagnose as base_diagnose
from .schedules import scheduled_world,TEST_ONLY_SCHEDULES
from .inference import diagnose
from .model import load


def trajectory(model,seed,length=90,amount=1,schedule='scrambled_ood',baseline=False,stop_at_first=True):
    template=dense_template(seed,'v712_heldout',amount)
    truth=pred=template.state
    stats=dict(completed=False,first_error=None,executed=0,reference_changes=0,
       exact_steps=0,exact_change_steps=0,invalid_stop=False,opposed_steps=0)
    for t in range(length):
        target=reference_transition(scheduled_world(template,truth,t,schedule))
        current=scheduled_world(template,pred,t,schedule)
        outcome=base_diagnose(model.backbone,current) if baseline else diagnose(model,current)
        good=outcome[:2]==target and outcome[2]['opposed_relations']==0
        changed=(target[0]!=truth)
        stats['reference_changes']+=int(changed)
        stats['exact_steps']+=int(good)
        stats['exact_change_steps']+=int(good and changed)
        if not good and stats['first_error'] is None:stats['first_error']=t+1
        stats['opposed_steps']+=int(outcome[2]['opposed_relations']>0)
        truth=target[0];pred=outcome[0]
        stats['executed']=t+1
        if outcome[2]['invalid_numeric']:
            stats['invalid_stop']=True;break
        if not good and stop_at_first:break
    # Teacher-only suffix determines the REAL activity density of the
    # complete scheduled episode; no network state is reset or corrected.
    for t in range(stats['executed'],length):
        target=reference_transition(scheduled_world(template,truth,t,schedule))
        stats['reference_changes']+=int(target[0]!=truth)
        truth=target[0]
    stats['completed']=(stats['first_error'] is None and stats['executed']==length)
    stats['stopped_after_first_error']=bool(stop_at_first and stats['first_error'] is not None and stats['executed']<length and not stats['invalid_stop'])
    return stats


def rollouts(model,seed=1770000,episodes=5,lengths=(45,90),amounts=(1,2,3),
             schedules=('standard','phase','scrambled','crossmix',*TEST_ONLY_SCHEDULES)):
    out={}
    for kind in schedules:
        out[kind]={}
        for length in lengths:
            details=[];base=[]
            for amount in amounts:
                for i in range(episodes):
                    s=seed+amount*10000+i*53
                    details.append(trajectory(model,s,length,amount,kind))
                    base.append(trajectory(model,s,length,amount,kind,True))
            def aggregate(rows):
                return {**{k:sum(int(r[k]) for r in rows) for k in ('completed','executed','reference_changes','exact_steps','exact_change_steps','invalid_stop','opposed_steps')},
                    'episodes':len(rows),'first_errors':[r['first_error'] for r in rows],'details':rows,
                    'mean_teacher_change_density':sum(r['reference_changes'] for r in rows)/max(1,len(rows)*length)}
            out[kind][str(length)]={'model':aggregate(details),'baseline':aggregate(base)}
    return out

def assess(model,seed=1770000,episodes=4,lengths=(45,90)):
    torch.set_num_threads(1)
    return dict(seed=seed,episodes=episodes,source='joint multi-effect synthetic family',
         ood_schedules=list(TEST_ONLY_SCHEDULES),
         model_start_checkpoint=model.parent_path,
         rollouts=rollouts(model,seed,episodes,lengths))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True)
    p.add_argument('--seed',type=int,default=1770000);p.add_argument('--episodes',type=int,default=4)
    p.add_argument('--lengths',type=int,nargs='+',default=[45,90]);p.add_argument('--out',required=True)
    a=p.parse_args();m=load(a.checkpoint);out=assess(m,a.seed,a.episodes,a.lengths)
    dest=Path(a.out);dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print([(k,v['90']['model']['completed'],v['90']['baseline']['completed'],round(v['90']['model']['mean_teacher_change_density'],3)) for k,v in out['rollouts'].items() if '90' in v])
