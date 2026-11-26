"""Supervised training of the PROPOSAL retriever, using partial clause labels.

IMPORTANT: symbolic labels are training targets only. No part of this module is
imported by inference. The v5.6 transition checkpoint remains untouched.
"""
import argparse
import json
import random
from pathlib import Path
import torch
from twm.schema import World
from twm_v56.pair_scenarios import key_door_world,relational_effect_world
from twm_v56.pair_eval import reversed_conditions_world
from twm_v56.pair_world import validate_pair
from .retriever import RoleRetriever,role_query,propose_bindings


def extra_distractors(world,seed,n):
    if n<=0:return world
    rng=random.Random(seed ^ 0x5AB712)
    entities=dict(world.entities)
    for i in range(n):entities[f'unrelated_{seed}_{i}']='entity'
    # Intentionally NOT giving a type hint for retrieval. All types are equal.
    return World(entities,world.facts,world.rules)


def make_world(seed,variant=0):
    if variant%5==0:
        w,a=key_door_world(seed,keys=3+seed%3,doors=3+(seed//3)%3)
    elif variant%5==1:
        w,a=relational_effect_world(seed,family=('pair','swapped','quad','alias')[seed%4])
    elif variant%5==2:
        w,a=reversed_conditions_world(seed)
    elif variant%5==3:
        w,a=key_door_world(seed,keys=2+seed%5,doors=2+(seed//5)%5,
                           allow_alias=bool(seed%2))
    else:
        w,a=key_door_world(seed,keys=4,doors=4)
    return extra_distractors(w,seed,seed%21),a


def teacher_unary_labels(world,action):
    """Training-only *relaxed* label: each role satisfies its incident clauses
    with the other free variable treated as wildcard. Does NOT select true
    two-variable bindings or determine final effects.
    """
    rule=validate_pair(world,action)
    labels=[]
    fixed=dict(zip(rule.params,action.args))
    for role in rule.free_vars:
        values=[]
        clauses=[c for c in rule.conditions if role in c.args]
        for ent in sorted(world.entities):
            env={**fixed,role:ent}
            is_candidate=True
            for c in clauses:
                ok=False
                for f in world.facts:
                    if c.pred!=f.pred or len(c.args)!=len(f.args):continue
                    if all(var not in env or env[var]==v for var,v in zip(c.args,f.args)):
                        ok=True;break
                if not ok:is_candidate=False;break
            values.append(float(is_candidate))
        labels.append(values)
    return torch.tensor(labels,dtype=torch.float32)


def measure_role_recall(model,*,start=50_000_000,count=100,budget=6):
    exact=chosen=positive=skips=0
    for i in range(count):
        w,a=make_world(start+i,i)
        target=teacher_unary_labels(w,a)
        selected,_=propose_bindings(model,w,a,budget=budget)
        names=tuple(sorted(w.entities))
        recovered=sum(int(names[j] in selected[r]) for r in range(2)
                      for j in range(len(names)) if target[r,j])
        n=int(target.sum().item())
        chosen+=recovered;positive+=n
        if n==0:skips+=1
        exact+=int(recovered==n)
    return {'complete_recall_worlds':exact,'worlds':count,
            'positive_entities_retrieved':chosen,'positive_entities_total':positive,
            'no_positive_worlds':skips,'budget':budget}


def pretrain_matcher(model, seed=7, steps=400):
    """Train differentiable literal matching from randomized partial features.

    These labels are independent training examples; inference only reads the
    learned matcher's output, never this formula.
    """
    gen=torch.Generator().manual_seed(seed+819)
    optim=torch.optim.AdamW(model.fact_match.parameters(),lr=.004)
    for step in range(steps):
        x=torch.zeros((640,10))
        x[:,0]=(torch.rand(640,generator=gen)>.19).float()
        x[:,1]=(torch.rand(640,generator=gen)>.15).float()
        x[:,6:10]=(torch.rand((640,4),generator=gen)>.48).float()
        x[:,2:6]=(torch.rand((640,4),generator=gen)>.35).float()*x[:,6:10]
        # 1/3 guaranteed positives, 1/3 near misses, 1/3 arbitrary.
        x[:200,:2]=1.
        x[:200,2:6]=x[:200,6:10]
        x[200:400,:2]=1.
        x[200:400,2:6]=x[200:400,6:10]
        idx=torch.randint(4,(200,),generator=gen)
        x[torch.arange(200)+200,2+idx]=0.
        x[torch.arange(200)+200,6+idx]=1.
        y=(x[:,0]*x[:,1]*torch.where(x[:,6:10]>0,
              x[:,2:6],torch.ones_like(x[:,2:6])).prod(-1))
        logit=model.fact_match(x).squeeze(-1)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logit,y)
        optim.zero_grad();loss.backward();optim.step()
    return float(loss.item())


def train(*,seed=7,steps=500,lr=.002,checkpoint=None,output=None):
    torch.manual_seed(seed);random.seed(seed)
    torch.set_num_threads(1)
    model=RoleRetriever()
    pretrain_loss=pretrain_matcher(model,seed)
    for p in model.fact_match.parameters():p.requires_grad_(False)
    optim=torch.optim.AdamW(model.parameters(),lr=lr)
    pool=[]
    for i in range(280):
        world,act=make_world(1_000_000+i,i)
        pool.append((role_query(world,act),teacher_unary_labels(world,act)))
    history=[]
    for step in range(steps):
        model.train()
        q,labels=pool[random.randrange(len(pool))]
        optim.zero_grad()
        loss=model.loss(q,labels,pos_weight=5.)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        optim.step()
        if (step+1)%100==0:
            model.eval()
            diagnostic=measure_role_recall(model,start=55_000_000,count=35,budget=6)
            history.append({'step':step+1,'loss':float(loss.item()),'validation':diagnostic})
            print(json.dumps(history[-1]),flush=True)
    model.eval()
    results={'seed':seed,'steps':steps,'matcher_pretrain_loss':pretrain_loss,'history':history,'heldout':measure_role_recall(model,start=56_000_000,count=120,budget=6)}
    if checkpoint:
        Path(checkpoint).parent.mkdir(parents=True,exist_ok=True)
        torch.save({'state_dict':model.state_dict(),'seed':seed,'steps':steps,
                    'model':'RoleRetriever','train_worlds':280},checkpoint)
    if output:
        Path(output).parent.mkdir(parents=True,exist_ok=True)
        Path(output).write_text(json.dumps(results,ensure_ascii=False,indent=2))
    return results


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=7)
    ap.add_argument('--steps',type=int,default=500)
    ap.add_argument('--checkpoint',type=str,default='checkpoints/v57_retriever_seed7.pt')
    ap.add_argument('--output',type=str,default='results_v57/train_seed7.json')
    args=ap.parse_args()
    train(**vars(args))
