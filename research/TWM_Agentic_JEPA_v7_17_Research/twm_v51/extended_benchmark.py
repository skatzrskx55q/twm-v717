"""External evaluation: per-world validation gate and autonomous 5-step rollouts."""
import argparse, json, random
from pathlib import Path
import torch
from twm_v50.train import load
from twm_v50.representation import encode_graphs
from .adaptive import LocalFineTunedWorldModel,ValidatedWorldAdapter
from .experiments import world_views,external_next


def evaluate_world(base,metadata,law,seed, *, support=24,queries=12,
                   steps=35,noise=0,horizon=5):
    observations,heldout=world_views(seed,law=law,support_count=support,
                        query_count=queries,noise=noise)
    direct=LocalFineTunedWorldModel(base,threshold=metadata['threshold'],seed=seed)
    safety=ValidatedWorldAdapter(base,threshold=metadata['threshold'],seed=seed)
    for g,y in observations:
        direct.observe(g,y); safety.observe(g,y)
    direct.fit(steps)
    cal=safety.fit(steps)
    results={'direct_exact':0,'gated_exact':0,'frozen_exact':0,'queries':0,
             'rollout_frozen':0,'rollout_adapt':0,'rollout_gated':0,
             'rollouts':0,'gated_accepted':int(cal['adopted'])}
    for g,truth in heldout:
        predicted=[]
        for model in (base,direct.model,safety.model):
            f,e,_,_,mask=encode_graphs([(g,g.bits)])
            with torch.no_grad():
                bits,_=model.predict_bits(f,e,mask,threshold=metadata['threshold'])
            predicted.append(tuple(int(x) for x in bits[0,:len(g.bits)].tolist()))
        results['queries']+=1
        for key, value in zip(('frozen_exact','direct_exact','gated_exact'),predicted):
            results[key]+=value==truth
    # Fresh rollouts with a fixed action schedule chosen without seeing outcomes.
    rng=random.Random(seed*101+17)
    for starting,_ in heldout[:min(3,len(heldout))]:
        actions=[]
        for _ in range(horizon):
            kind=rng.choice((0,0,1,2))
            actors=[i for i,t in enumerate(starting.types) if t==(1 if kind==1 else 0)]
            actions.append((kind,rng.choice(actors)))
        truth=starting
        guesses=[starting]*3
        all_correct=[True]*3
        for kind,node in actions:
            truth=truth.with_action(kind,node)
            after=external_next(truth,law)
            truth=truth.new_bits(after)
            for i,model in enumerate((base,direct.model,safety.model)):
                features,edges,_,_,mask=encode_graphs([(guesses[i].with_action(kind,node),guesses[i].bits)])
                with torch.no_grad():
                    out,_=model.predict_bits(features,edges,mask,threshold=metadata['threshold'])
                guesses[i]=guesses[i].new_bits(tuple(int(x) for x in out[0,:len(truth.bits)].tolist()))
                all_correct[i]&=guesses[i].bits==truth.bits
        results['rollouts']+=1
        for k,ok in zip(('rollout_frozen','rollout_adapt','rollout_gated'),all_correct):
            results[k]+=ok
    return results


def run(*,worlds=10,seed=928000,noise=0,support=24,horizon=5,
        output='results_v51/extended.json',laws=('toggle','set','parity','clear')):
    torch.set_num_threads(1)
    base,meta=load('checkpoints/jepa.pt')
    results={'config':{'worlds_per_law':worlds,'seed':seed,'noise':noise,
        'support':support,'horizon':horizon,'laws':list(laws)},'results':{}}
    for j,law in enumerate(laws):
        aggregate={}
        for i in range(worlds):
            row=evaluate_world(base,meta,law,seed+j*10000+i,
                         support=support,noise=noise,horizon=horizon)
            for k,v in row.items(): aggregate[k]=aggregate.get(k,0)+v
        results['results'][law]=aggregate
        print(law,aggregate,flush=True)
    Path(output).parent.mkdir(exist_ok=True,parents=True)
    Path(output).write_text(json.dumps(results,indent=2,ensure_ascii=False))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--worlds',type=int,default=10)
    p.add_argument('--seed',type=int,default=928000)
    p.add_argument('--noise',type=float,default=0)
    p.add_argument('--support',type=int,default=24)
    p.add_argument('--output',default='results_v51/extended.json')
    a=p.parse_args()
    run(worlds=a.worlds,seed=a.seed,noise=a.noise,support=a.support,output=a.output)
