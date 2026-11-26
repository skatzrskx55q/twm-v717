"""Fairly compares active neural, random, repeat and exact symbolic policies."""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
import torch
from .data import generate
from .model import MODES,HYPOTHESES,neural_infer,symbolic_infer,propose_probe,load


def run_episode(world,model,policy='active',budget=6):
    obs=world.passive(); rng=random.Random(world.seed*2381+budget*7)
    picked=[]
    for step in range(budget):
        if policy=='symbolic':ev,ps=symbolic_infer(obs,world.ctx,noise=max(.01,world.noise))
        else:ev,ps=neural_infer(obs,world.ctx,model)
        if policy=='repeat':chosen=(True,True,True)
        elif policy=='random':chosen=rng.choice(MODES)
        elif policy=='random_unique':
            remaining=[m for m in MODES if m not in set(picked) | {MODES[0],MODES[-1]}]
            chosen=rng.choice(remaining) if remaining else rng.choice(MODES)
        elif policy=='fixed_unique':
            remaining=[m for m in MODES if m not in set(picked) | {MODES[0],MODES[-1]}]
            chosen=remaining[0] if remaining else MODES[-1]
        else:
            # Prefer as-yet-untried interventions for noiseless identification;
            # allow repeats once all modes are covered, for noisy evidence.
            used={MODES[0],MODES[-1],*picked}
            eligible=tuple(m for m in MODES if m not in used) or MODES
            chosen,_=propose_probe(ps,eligible)
        if chosen is None:break
        picked.append(chosen)
        # ONLY the benchmark drives synthetic oracle observations; no environment
        # is imported by neural inference or by the active policy code.
        obs.append(world.trial(chosen,1000+step))
    if policy=='symbolic':ev,ps=symbolic_infer(obs,world.ctx,noise=max(.01,world.noise))
    else:ev,ps=neural_infer(obs,world.ctx,model)
    found={atom:int(max(range(len(probs)),key=lambda j:probs[j])) for (_,atom),probs in zip(ev.templates,ps)}
    exact=sum(found.get(atom,-1)==lab for atom,lab in zip(world.effects,world.labels))
    return {'world_exact':exact==len(world.effects),'effects_correct':exact,
            'n_effects':len(world.effects),'probes':[list(map(int,x)) for x in picked],
            'candidate_recall':sum(atom in found for atom in world.effects)/len(world.effects)}


def benchmark(seed=380900,n=60,budget=6,n_effects=6,noise=0.,output=None):
    torch.set_num_threads(1)
    model=load('checkpoints/twm_v38_multifactor.pt')
    strategies=('active','symbolic','random_unique','fixed_unique','random','repeat')
    summary={s:{'world_exact':0,'effects_correct':0,'total_effects':0,'candidate_recall':0.} for s in strategies}
    for i in range(n):
        world=generate(seed+i*13,n_effects=n_effects,chain_len=2+(i%7),noise=noise)
        for s in strategies:
            result=run_episode(world,model,s,budget)
            summary[s]['world_exact']+=int(result['world_exact'])
            summary[s]['effects_correct']+=result['effects_correct']
            summary[s]['total_effects']+=result['n_effects']
            summary[s]['candidate_recall']+=result['candidate_recall']
    for item in summary.values():
        item['world_accuracy']=item['world_exact']/n
        item['effect_accuracy']=item['effects_correct']/item['total_effects']
        item['candidate_recall']/=n
    result={'task':'two observable binary context factors + action, fixed 17 monotone mechanisms',
        'seed':seed,'worlds':n,'budget':budget,'n_effects':n_effects,'noise':noise,
        'remote_effects':'effect atoms attached to distal object; no across-world graph alignment benchmark',
        'model':'v3.8 trained neural classifier, not end-to-end JEPA','baselines':summary,
        'warning':'Symbolic baseline has the same hypothesis grammar; comparisons do not establish neural advantage.'}
    if output:
        Path(output).parent.mkdir(exist_ok=True,parents=True)
        Path(output).write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=380900)
    p.add_argument('--n',type=int,default=60)
    p.add_argument('--budget',type=int,default=6)
    p.add_argument('--n-effects',type=int,default=6)
    p.add_argument('--noise',type=float,default=0.)
    p.add_argument('--out',default='results_v38/benchmark_a.json')
    a=p.parse_args()
    benchmark(a.seed,a.n,a.budget,a.n_effects,a.noise,a.out)
