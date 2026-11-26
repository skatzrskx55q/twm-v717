"""Held-out full-state audit. Teacher is strictly evaluation-only here."""
import argparse,json
from pathlib import Path
import torch
from twm_v712.evaluate import trajectory
from twm_v77.world import make_case,reference_transition
from twm_v711.inference import diagnose as baseline_diagnose
from .inference import diagnose
from .model import load

SCHEDULES=('standard','scrambled_ood','blockmix','alternate')

def run(model,seed=2250000,episodes=3,amounts=(1,2),lengths=(45,90)):
    torch.set_num_threads(1)
    out={}
    for schedule in SCHEDULES:
        for length in lengths:
            rows=[];bases=[]
            for amount in amounts:
                for k in range(episodes):
                    worldseed=seed+amount*20000+k*71
                    rows.append(trajectory(model,worldseed,length,amount,schedule,False))
                    bases.append(trajectory(model,worldseed,length,amount,schedule,True))
            def agg(src):
                return dict(episodes=len(src),full=sum(int(r['completed']) for r in src),
                    sum_exact_pre_error=sum(r['exact_steps'] for r in src),
                    ref_changes=sum(r['reference_changes'] for r in src),
                    ref_density=sum(r['reference_changes'] for r in src)/max(1,len(src)*length),
                    invalid=sum(r['invalid_stop'] for r in src),
                    first_errors=[r['first_error'] for r in src],details=src)
            out[f'{schedule}_{length}']=dict(model=agg(rows),baseline=agg(bases))
    # Static worlds from a SEPARATE synthetic world family; no training on these.
    scenarios=('compatible','resource_conflict','relation_conflict','mixed','none','ordinary')
    ones=[]
    for scenario in scenarios:
        ours=base=0;both=0;n=48
        for k in range(n):
            world=make_case(seed+70000+k*47,scenario,domain='v713_heldout_static')
            truth=reference_transition(world)
            a=diagnose(model,world);b=baseline_diagnose(model.backbone,world)
            aok=(a[:2]==truth and not a[2]['opposed_relations'])
            bok=(b[:2]==truth and not b[2]['opposed_relations'])
            ours+=int(aok);base+=int(bok);both+=int(aok and bok)
        ones.append(dict(scenario=scenario,n=n,model=ours,baseline=base,both=both))
    return dict(seed=seed,episodes=episodes,amounts=list(amounts),lengths=list(lengths),
         schedules=list(SCHEDULES),world_family='joint multi-effect synthetic',
         reference_only_for_evaluation=True,rollouts=out,one_step=ones)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True)
    p.add_argument('--seed',type=int,default=2250000);p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--lengths',type=int,nargs='+',default=[45,90]);p.add_argument('--out',required=True)
    a=p.parse_args();m=load(a.checkpoint);obj=run(m,a.seed,a.episodes,lengths=tuple(a.lengths))
    dest=Path(a.out);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    print('checkpoint',a.checkpoint)
    for s,v in obj['rollouts'].items():print(s,'full',v['model']['full'],'baseline',v['baseline']['full'],'density',round(v['model']['ref_density'],3))
    print('static', [(i['scenario'],i['model'],i['baseline']) for i in obj['one_step']])
