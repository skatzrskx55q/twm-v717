"""Fixed, new-seed, dense autonomous audits; ground truth evaluation only."""
import argparse,json
from pathlib import Path
import torch
from twm_v77.world import make_case,reference_joint,reference_transition,write_joint
from twm_v715.model import load as load_v715
from .model import load
from .diagnostics import first_failure,summarize

SCHEDULES=('standard','scrambled_ood','blockmix','alternate')
SCENARIOS=('compatible','resource_conflict','relation_conflict','mixed','none','ordinary')

def evaluate(models,seed=9160000,episodes=6,length=90,static_per_scenario=15):
    torch.set_num_threads(1)
    result={'audit_seed':seed,'episodes_per_schedule':episodes,'length':length,
            'static_per_scenario':static_per_scenario,'schedules':{},'static':{},
            'all_actions_fixed_by_seed_and_tick':True,'teacher_only_evaluation':True}
    for schedule in SCHEDULES:
        cases=[(seed+e*71+6000,e%3+1) for e in range(episodes)]
        result['schedules'][schedule]={}
        for label,model in models.items():
            rows=[first_failure(model,world_seed,schedule,length,amount) for world_seed,amount in cases]
            result['schedules'][schedule][label]=dict(summary=summarize(rows),cases=rows)
    for scenario in SCENARIOS:
        worlds=[make_case(seed+50000+i*47,scenario,domain='v716_eval') for i in range(static_per_scenario)]
        gold=[reference_transition(w) for w in worlds]
        out={}
        for label,model in models.items():
            exact=0;extra=0;missing=0;conflicts=0;invalid=0
            for world,target in zip(worlds,gold):
                selected=model.selection(world)
                predicted,accepted,diag=write_joint(world,selected)
                good=(predicted,accepted)==target and not diag['opposed_relations']
                exact+=int(good)
                g=set(reference_joint(world));p=set(selected)
                extra+=len(p-g);missing+=len(g-p)
                conflicts+=int(bool(diag['opposed_relations']));invalid+=int(diag['invalid_numeric'])
            out[label]={'full_exact':exact,'total':len(worlds),'extra_effects':extra,
                        'omitted_effects':missing,'opposing_relations':conflicts,'invalid_numeric':invalid}
        result['static'][scenario]=out
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=9160000)
    ap.add_argument('--episodes',type=int,default=6);ap.add_argument('--length',type=int,default=90)
    ap.add_argument('--static-per-scenario',type=int,default=15)
    ap.add_argument('--out',default='results_v716/audit_A.json')
    args=ap.parse_args()
    models={'v715':load_v715('checkpoints_v715/checkpoint_851.pt')}
    for n in (861,862,863):
        q=Path(f'checkpoints_v716/checkpoint_{n}.pt')
        if q.exists():models[f'v716_{n}']=load(q)
    r=evaluate(models,args.seed,args.episodes,args.length,args.static_per_scenario)
    dest=Path(args.out);dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
    for schedule,modelscores in r['schedules'].items():
        print(schedule,{k:v['summary']['complete'] for k,v in modelscores.items()})
    print('static',{k:{m:vals['full_exact'] for m,vals in r['static'][k].items()} for k in SCENARIOS})
