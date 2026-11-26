"""Separate no-oracle symbolic reference vs learned full v2.5 predictor."""
import argparse,random,json
from pathlib import Path
from .train import load
from .data import multi_hop_episode
from .stress import twin_endpoint_episode
from .baselines import symbolically_transfer_with_neural_legality


def evaluate(n=30,seed=76543):
    import torch
    torch.set_num_threads(min(2,torch.get_num_threads()))
    model=load()
    rng=random.Random(seed);rows=[]
    for hops in range(1,9):
        for mode in ('ordinary','twins','marker'):
            counts={'neural_exact':0,'symbolic_exact':0,'neural_abstain':0,'symbolic_abstain':0}
            for _ in range(n):
                if mode=='ordinary':t=multi_hop_episode(rng,split='hold_baseline',hops=hops,distractors=3)
                else:t,_,_=twin_endpoint_episode(rng,split='hold_baseline',hops=hops,marker=mode=='marker')
                nw,ok,p,ni=model.predict_audited(t.demonstration,t.target,t.action)
                sw,si=symbolically_transfer_with_neural_legality(t.demonstration,t.target,t.action,model)
                counts['neural_exact']+=int(nw.facts==t.truth.facts)
                counts['symbolic_exact']+=int(sw.facts==t.truth.facts)
                counts['neural_abstain']+=int(ni['status']=='partial_ambiguous')
                counts['symbolic_abstain']+=int(si['status']=='partial_ambiguous')
            rows.append({'hops':hops,'mode':mode,'n':n,'counts':counts})
            print(hops,mode,counts,flush=True)
    return {'seed':seed,'n_per_group':n,'rows':rows,
    'notes':'Symbolic baseline is NOT part of TWM inference, is hand-coded graph search, but uses same NEURAL validity head and no oracle. Ambiguous tasks have no unique correct answer from public input; abstentions are counted separately.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=30)
    p.add_argument('--seed',type=int,default=76543)
    p.add_argument('--json',default='results_v25/neural_vs_symbolic.json')
    a=p.parse_args();dst=Path(a.json);del a.json
    r=evaluate(**vars(a));dst.parent.mkdir(exist_ok=True,parents=True)
    dst.write_text(json.dumps(r,ensure_ascii=False,indent=2))
