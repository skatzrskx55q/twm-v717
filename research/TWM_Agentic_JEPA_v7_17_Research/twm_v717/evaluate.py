"""Held-out full-state evaluations. Reference transitions ONLY used in this file."""
import argparse,json
from pathlib import Path
import torch
from twm_v714.diagnostics import first_error,summary
from twm_v716.diagnostics import first_failure,summarize
from twm_v77.world import make_case,reference_transition,reference_joint,write_joint
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v711.model import load as load_parent
from .model import load

SCHEDULES=('standard','scrambled_ood','blockmix','alternate')
SCENARIOS=('compatible','resource_conflict','relation_conflict','mixed','none','ordinary')

def reference_density(seed,schedule,length,amount):
    from twm_v77.world import reference_transition
    t=dense_template(seed,'v716_eval',amount);state=t.state;changes=0
    for tick in range(length):
        w=scheduled_world(t,state,tick,schedule)
        new,_=reference_transition(w);changes+=int(new!=state);state=new
    return changes

def audit(models,seed=9171000,episodes=5,length=90,statics=12):
    torch.set_num_threads(1)
    output={'seed':seed,'episode_count_per_schedule':episodes,'length':length,
            'static_per_scenario':statics,'teacher_inference':False,
            'statics':{},'schedules':{}}
    for sched in SCHEDULES:
        cases=[(seed+u*71+6000,u%3+1) for u in range(episodes)]
        density=sum(reference_density(s,sched,length,a) for s,a in cases)
        output['schedules'][sched]={'reference_changes':density,
            'reference_change_density':round(density/(episodes*length),4), 'models':{}}
        for name,model in models.items():
            reports=[first_failure(model,s,sched,length,a) for s,a in cases]
            output['schedules'][sched]['models'][name]={'summary':summarize(reports),'cases':reports}
    for scenario in SCENARIOS:
        worlds=[make_case(seed+50000+i*47,scenario,domain='v717_heldout') for i in range(statics)]
        gold=[reference_transition(w) for w in worlds]
        output['statics'][scenario]={}
        for name,model in models.items():
            metrics={'exact':0,'total':statics,'extra_effects':0,'missing_effects':0,
                     'invalid_numeric':0,'opposed_relations':0}
            for world,truth in zip(worlds,gold):
                choice=model.selection(world)
                new,yes,diag=write_joint(world,choice)
                metrics['exact']+=int((new,yes)==truth and not diag['opposed_relations'])
                correct=set(reference_joint(world));proposed=set(choice)
                metrics['extra_effects']+=len(proposed-correct)
                metrics['missing_effects']+=len(correct-proposed)
                metrics['invalid_numeric']+=int(diag['invalid_numeric'])
                metrics['opposed_relations']+=int(bool(diag['opposed_relations']))
            output['statics'][scenario][name]=metrics
    return output

def summarise(raw):
    metrics={}
    for name in raw['schedules']['standard']['models']:
        metrics[name]={'static_exact':sum(v[name]['exact'] for v in raw['statics'].values()),
          'static_total':sum(v[name]['total'] for v in raw['statics'].values()),
          'trajectories':{k:v['models'][name]['summary'] for k,v in raw['schedules'].items()}}
    return metrics

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=9171000)
    ap.add_argument('--episodes',type=int,default=5);ap.add_argument('--length',type=int,default=90)
    ap.add_argument('--statics',type=int,default=12);ap.add_argument('--out',required=True)
    a=ap.parse_args()
    models={'parent811':load_parent('checkpoints_v711/checkpoint_811.pt'),
            'parent812':load_parent('checkpoints_v711/checkpoint_812.pt')}
    for key in (871,872,873,874):
        p=Path(f'checkpoints_v717/checkpoint_{key}.pt')
        if p.exists():models[f'v717_{key}']=load(p)
    data=audit(models,a.seed,a.episodes,a.length,a.statics)
    out=Path(a.out);out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(summarise(data),ensure_ascii=False,indent=2))
