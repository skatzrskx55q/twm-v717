"""Matched held-out audit for v7.15; reference functions are evaluation-only."""
import argparse, json
from pathlib import Path
import torch
from twm_v714.diagnostics import first_error, summary
from twm_v77.world import make_case, reference_transition
from twm_v77.world import write_joint
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from .model import load
from .inference import diagnose

SCHEDULES=('standard','scrambled_ood','blockmix','alternate')
SCENARIOS=('compatible','resource_conflict','relation_conflict','mixed','none','ordinary')

def activity(seed,schedule,length=90,amount=1):
    t=dense_template(seed,'v715_eval_activity',amount); state=t.state; changed=0
    for tick in range(length):
        w=scheduled_world(t,state,tick,schedule)
        after,_=reference_transition(w); changed += int(after != state); state=after
    return changed

def evaluate(model,seed=3650000,episodes=4,length=90,static_per_scenario=12):
    torch.set_num_threads(1); parent=model.backbone
    out={'seed':seed,'episodes':episodes,'length':length,'schedules':{},'static':{},
         'same_initial_worlds':True,'teacher_inference':False}
    for schedule in SCHEDULES:
        rows=[]; bases=[]; changes=[]
        for i in range(episodes):
            worldseed=seed+i*71+10000; amount=1+i%3
            rows.append(first_error(model,worldseed,schedule,length,amount))
            bases.append(first_error(parent,worldseed,schedule,length,amount))
            changes.append(activity(worldseed,schedule,length,amount))
        out['schedules'][schedule]={'model':summary(rows),'parent':summary(bases),
            'reference_change_count':sum(changes),
            'reference_change_density':round(sum(changes)/(episodes*length),4),
            'model_cases':rows,'parent_cases':bases}
    for scenario in SCENARIOS:
        good=old=both=regressions=0
        for j in range(static_per_scenario):
            w=make_case(seed+80000+j*47,scenario,domain='v715_heldout_static')
            truth=reference_transition(w); a=diagnose(model,w); b=diagnose(parent,w)
            aok=(a[:2]==truth and not a[2]['opposed_relations'])
            bok=(b[:2]==truth and not b[2]['opposed_relations'])
            good+=int(aok); old+=int(bok); both+=int(aok and bok)
            regressions+=int(not aok and bok)
        out['static'][scenario]={'total':static_per_scenario,'model':good,'parent':old,
            'both':both,'new_regressions':regressions}
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True)
    p.add_argument('--seed',type=int,default=3650000);p.add_argument('--episodes',type=int,default=4)
    p.add_argument('--static-per-scenario',type=int,default=12);p.add_argument('--out',required=True)
    a=p.parse_args(); m=load(a.checkpoint)
    r=evaluate(m,a.seed,a.episodes,static_per_scenario=a.static_per_scenario)
    q=Path(a.out);q.parent.mkdir(exist_ok=True,parents=True);q.write_text(json.dumps(r,indent=2))
    print('checkpoint',a.checkpoint,'seed',a.seed)
    print('static',sum(x['model'] for x in r['static'].values()),'parent',sum(x['parent'] for x in r['static'].values()))
    for k,v in r['schedules'].items():print(k,'full',v['model']['complete'],'parent',v['parent']['complete'],'change_density',v['reference_change_density'])
