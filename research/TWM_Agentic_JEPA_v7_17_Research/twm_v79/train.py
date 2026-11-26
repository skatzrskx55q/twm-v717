"""Train aggregate-resource energy on teacher full subset labels.

Training-only: reference_joint is permitted for supervision; inference never
reads it. Optionally augment with neural-generated on-policy states, with the
teacher labeling the NEXT transition of that *predicted* state.
"""
import json,random,time,argparse
from pathlib import Path
from dataclasses import replace
import torch
from torch.nn import functional as F
from twm_v77.world import SCENARIOS,make_case,reference_joint,write_joint
from twm_v78.train import load as load_v78
from .model import AggregateResourceEnergy


def record(model,w):
    x,p,prior,ctx,locations=model.features(w)
    reference=set(reference_joint(w))
    bits=sum(1<<i for i,loc in enumerate(locations) if loc in reference)
    return (x,p,prior,ctx,bits),len(reference),len(reference.intersection(locations))


def standard_data(model,seed,count,domain):
    result=[];positive=0;recalled=0;multi=0
    for i in range(count):
        world=make_case(seed+i,SCENARIOS[i%len(SCENARIOS)],n=7,laws=4,domain=domain)
        r,n,k=record(model,world)
        result.append(r);positive+=n;recalled+=k;multi+=int(n>=2)
    return result,dict(worlds=count,positives=positive,recalled=recalled,multiple_effect_worlds=multi)


def self_state_data(model,seed,episodes=90,horizon=6):
    """Unrepaired learner-generated states, oracle labels only at collection."""
    result=[];invalid=0;mutating=0;steps=0
    for i in range(episodes):
        world=make_case(seed+i,'mixed',n=7,laws=5,domain='v79_onpolicy')
        state=world.state
        for t in range(horizon):
            indices=[(t+k)%5 for k in range(4)]
            current=replace(world,state=state,proposals=tuple(world.proposals[j] for j in indices))
            r,_,_=record(model,current)
            result.append(r)
            proposed=model.parent.selection(current)
            next_state,_,diag=write_joint(current,proposed)
            mutating+=int(bool(proposed));steps+=1
            if diag['invalid_numeric']:
                invalid+=1;break
            state=next_state
    return result,dict(episodes=episodes,recorded=steps,mutating=mutating,invalid_stopped=invalid)


def train(seed=791,steps=430,worlds=1550,lr=.0017,parent_path='checkpoints_v78/checkpoint_781.pt',
          out='checkpoints_v79',use_aggregate=True,onpolicy=True):
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed)
    t0=time.monotonic();rand=random.Random(seed*37)
    model=AggregateResourceEnergy(load_v78(parent_path),width=64,use_aggregate=use_aggregate)
    train_set,dist=standard_data(model,seed*100000,worlds,f'v79train{seed}')
    valid,validdist=standard_data(model,seed*100000+60000,260,f'v79validation{seed}')
    additional=[];extra={}
    if onpolicy:additional,extra=self_state_data(model,seed*100000+90000,episodes=80,horizon=6)
    train_set+=additional
    optim=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=lr,weight_decay=.0002)
    best=-1;state=None;logs=[]
    for step in range(steps):
        model.train();optim.zero_grad()
        for _ in range(12):
            x,p,prior,ctx,target=train_set[rand.randrange(len(train_set))]
            scores=model.energies(x,p,prior,ctx)
            loss=F.cross_entropy(scores[None],torch.tensor([target]))
            (loss/12).backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),3.0)
        optim.step()
        if step%40==0 or step==steps-1:
            model.eval()
            with torch.no_grad():
                correct=sum(int(int(model.energies(x,p,prior,ctx).argmax())==target) for x,p,prior,ctx,target in valid)
            logs.append(dict(step=step,validation_subset_exact=correct,total=len(valid)))
            if correct>best:
                best=correct;state={k:v.clone().detach() for k,v in model.state_dict().items()}
    model.load_state_dict(state);model.eval()
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.save(dict(model=model.state_dict(),parent_path=parent_path,width=model.width,
        use_aggregate=use_aggregate,onpolicy=onpolicy,steps=steps,seed=seed),out/f'checkpoint_{seed}.pt')
    report=dict(seed=seed,steps=steps,worlds=worlds,use_aggregate=use_aggregate,onpolicy=onpolicy,
        parent_path=parent_path,train_distribution=dist,validation_distribution=validdist,
        self_state_collection=extra,best_validation_exact=best,log=logs,
        seconds=round(time.monotonic()-t0,2))
    (out/f'train_{seed}.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    return model,report


def load(path):
    cfg=torch.load(path,map_location='cpu',weights_only=True)
    model=AggregateResourceEnergy(load_v78(cfg['parent_path']),cfg['width'],cfg['use_aggregate'])
    model.load_state_dict(cfg['model']);model.eval();return model

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=791);ap.add_argument('--steps',type=int,default=430)
    ap.add_argument('--worlds',type=int,default=1550)
    ap.add_argument('--no-aggregate',action='store_true');ap.add_argument('--no-onpolicy',action='store_true')
    a=ap.parse_args()
    _,report=train(a.seed,a.steps,a.worlds,use_aggregate=not a.no_aggregate,onpolicy=not a.no_onpolicy)
    print('best',report['best_validation_exact'],'seconds',report['seconds'])
