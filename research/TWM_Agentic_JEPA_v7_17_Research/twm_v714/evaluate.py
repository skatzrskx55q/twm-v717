"""Held-out full-world first-divergence audit; reference is evaluation-only."""
import argparse,json
from pathlib import Path
import torch
from twm_v714.diagnostics import first_error,summary
from twm_v714.model import load
from twm_v77.world import make_case,reference_transition
from twm_v711.inference import diagnose
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world

SCHEDULES=('standard','scrambled_ood','blockmix','alternate')
SCENARIOS=('compatible','resource_conflict','relation_conflict','mixed','none','ordinary')

def activity(seed,schedule,length=90,amount=1):
    t=dense_template(seed,'v714_diagnostic',amount)
    state=t.state;changed=0
    for tick in range(length):
        w=scheduled_world(t,state,tick,schedule)
        after,_=reference_transition(w)
        changed+=int(after!=state);state=after
    return changed

def evaluate(model,seed=3250000,episodes=8,length=90,static_per_scenario=20,skip_activity=False):
    torch.set_num_threads(1)
    parent=model.backbone
    out=dict(seed=seed,episodes=episodes,length=length,schedules={},static={},
         same_initial_worlds=True,teacher_inference=False)
    for schedule in SCHEDULES:
        rows=[];bases=[];changes=[]
        for i in range(episodes):
            worldseed=seed+i*71+10000
            amount=1+i%3
            rows.append(first_error(model,worldseed,schedule,length,amount))
            bases.append(first_error(parent,worldseed,schedule,length,amount))
            if not skip_activity:changes.append(activity(worldseed,schedule,length,amount))
        out['schedules'][schedule]=dict(model=summary(rows),parent=summary(bases),
           reference_change_count=sum(changes) if changes else None,reference_change_density=round(sum(changes)/(episodes*length),4) if changes else None,
           model_cases=rows,parent_cases=bases)
    for scenario in SCENARIOS:
        ok=old=both=0;extra_wrong=0
        for j in range(static_per_scenario):
            w=make_case(seed+80000+j*47,scenario,domain='v714_heldout_static')
            truth=reference_transition(w)
            a=diagnose(model,w)
            b=diagnose(parent,w)
            aok=(a[:2]==truth and not a[2]['opposed_relations'])
            bok=(b[:2]==truth and not b[2]['opposed_relations'])
            ok+=int(aok);old+=int(bok);both+=int(aok and bok)
            extra_wrong+=int(not aok and bok)
        out['static'][scenario]=dict(total=static_per_scenario,model=ok,parent=old,
            both=both,new_regressions=extra_wrong)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True)
    p.add_argument('--seed',type=int,default=3250000)
    p.add_argument('--episodes',type=int,default=8)
    p.add_argument('--static-per-scenario',type=int,default=20)
    p.add_argument('--out',required=True)
    p.add_argument('--skip-activity',action='store_true')
    a=p.parse_args();m=load(a.checkpoint)
    report=evaluate(m,a.seed,a.episodes,static_per_scenario=a.static_per_scenario,skip_activity=a.skip_activity)
    path=Path(a.out);path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print('checkpoint',a.checkpoint,'seed',a.seed)
    print('static',sum(x['model'] for x in report['static'].values()),'parent',sum(x['parent'] for x in report['static'].values()))
    for name,row in report['schedules'].items():
        print(name,'full',row['model']['complete'],'parent',row['parent']['complete'],
              'first_error_avg',row['model']['first_error_mean'], 'changes',row['reference_change_density'])
