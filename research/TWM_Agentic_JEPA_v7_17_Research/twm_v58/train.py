"""Supervise NEURAL pair-score from condition matches (training only).
The next-state oracle is NEVER called at inference time. The held-out generators
are disjoint from training. v5.6 final-state model remains frozen.
"""
import json
import random
from pathlib import Path
from itertools import product
import torch
from twm.schema import Atom,Action,World
from twm_v56.pair_world import validate_pair
from twm_v56.pair_scenarios import key_door_world,relational_effect_world
from twm_v56.pair_eval import reversed_conditions_world
from twm_v57.retriever import RoleRetriever
from .pair_verifier import load_from_v57,pair_features


def permutation_world(seed,keys=10,doors=10,edges=1,*,shuffle=True):
    """Many individually plausible role objects, few or many jointly valid pairs.
    Matching is randomized independently of identifier order. Also supports
    scenes with all keys touching multiple doors (irreducible dense output).
    """
    rng=random.Random(seed*17+17)
    pre=f'world_{seed}_'
    actor=pre+'actor'
    items=[pre+f'object_{i}' for i in range(keys)]
    targets=[pre+f'device_{i}' for i in range(doors)]
    if shuffle:rng.shuffle(items);rng.shuffle(targets)
    names=[actor]+items+targets
    rng.shuffle(names)
    syms=[pre+str(i)+'relation' for i in range(5)]
    from twm_v56.pair_world import PairRule
    cond=(Atom(syms[0],('person','held')),
          Atom(syms[1],('held','target')),
          Atom(syms[2],('person','target')))
    rule=PairRule('interact',('person',),('held','target'),cond,
                  (Atom(syms[3],('target',)),),(Atom(syms[4],('target',)),))
    facts={Atom(syms[4],(v,)) for v in targets}
    facts.update(Atom(syms[0],(actor,k)) for k in items)
    facts.update(Atom(syms[2],(actor,d)) for d in targets)
    for k in items:
        for d in rng.sample(targets,min(edges,len(targets))):
            facts.add(Atom(syms[1],(k,d)))
    if seed%3==0:
        for _ in range(3):
            random_cond=rng.choice(cond)
            facts.add(Atom(random_cond.pred,tuple(rng.choice(names) for _ in random_cond.args)))
    return World({x:'entity' for x in names},frozenset(facts),{'interact':rule}),Action('interact',(actor,))


def generated(seed):
    g=seed%7
    if g==0:return key_door_world(seed,keys=3+seed%7,doors=3+(seed//7)%7)
    if g==1:return relational_effect_world(seed,family=['pair','swapped','quad','alias'][seed%4])
    if g==2:return reversed_conditions_world(seed)
    if g==3:return permutation_world(seed,keys=4+seed%6,doors=4+(seed//3)%6,edges=1)
    if g==4:return permutation_world(seed,keys=7,doors=8,edges=2)
    if g==5:return permutation_world(seed,keys=12,doors=12,edges=1)
    return permutation_world(seed,keys=8,doors=8,edges=4)


def true_pair_labels(world,action,pairs):
    """Teacher-only exact joint binding labels; never imported by runtime module."""
    r=validate_pair(world,action)
    vals=[]
    for pair in pairs:
        env=dict(zip(r.params+r.free_vars,action.args+tuple(pair)))
        vals.append(float(all(Atom(c.pred,tuple(env[t] for t in c.args)) in world.facts
                     for c in r.conditions)))
    return torch.tensor(vals,dtype=torch.float32)


def load_retriever(seed=7):
    retriever=RoleRetriever()
    ck=torch.load(f'checkpoints/v57_retriever_seed{seed}.pt',map_location='cpu',weights_only=True)
    retriever.load_state_dict(ck['state_dict'])
    retriever.eval()
    return retriever


def prepare_pool(verifier,*,start,count):
    pool=[]
    verifier.eval()
    for i in range(count):
        world,action=generated(start+i)
        entities=tuple(sorted(world.entities))
        pairs=tuple(product(entities,repeat=2))
        q=pair_features(world,action,pairs)
        with torch.no_grad():
            evidence=verifier.evidences(q).cpu()
        target=true_pair_labels(world,action,pairs)
        pool.append((evidence,target))
    return pool


def train(seed=11,retriever_seed=7,steps=650,*,output=None,checkpoint=None):
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed)
    verifier=load_from_v57(load_retriever(retriever_seed))
    pool=prepare_pool(verifier,start=40_000_000,count=190)
    validation=prepare_pool(verifier,start=41_000_000,count=45)
    all_x=torch.cat([x for x,_ in pool]);all_y=torch.cat([y for _,y in pool])
    val_x=torch.cat([x for x,_ in validation]);val_y=torch.cat([y for _,y in validation])
    print('train_pairs',len(all_y),'positive',int(all_y.sum()),'val_pairs',len(val_y),flush=True)
    optim=torch.optim.AdamW(verifier.aggregate.parameters(),lr=.002)
    history=[]
    for it in range(steps):
        ix=torch.randint(len(all_y),(512,))
        x=all_x[ix];y=all_y[ix]
        optim.zero_grad(); loss=verifier.loss_evidence(x,y,pos_weight=6.)
        loss.backward();optim.step()
        if (it+1)%130==0:
            verifier.eval()
            with torch.no_grad():
                logits=verifier.forward_evidence(val_x)
                pred=logits>=0
                tp=int((pred&(val_y>0)).sum());fp=int((pred&(val_y==0)).sum());fn=int(((~pred)&(val_y>0)).sum())
            h={'step':it+1,'loss':round(float(loss.item()),5),'validation_tp':tp,'fp':fp,'fn':fn}
            history.append(h);print('train',seed,h,flush=True)
    verifier.eval()
    if checkpoint:
        Path(checkpoint).parent.mkdir(parents=True,exist_ok=True)
        torch.save({'model':'PairVerifier','state_dict':verifier.state_dict(),
                    'seed':seed,'retriever_seed':retriever_seed,
                    'training_pair_count':len(all_y)},checkpoint)
    report={'seed':seed,'retriever_seed':retriever_seed,'steps':steps,
            'training_worlds':190,'validation_worlds':45,'history':history}
    if output:
        Path(output).parent.mkdir(parents=True,exist_ok=True)
        Path(output).write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=11)
    p.add_argument('--retriever-seed',type=int,default=7)
    p.add_argument('--steps',type=int,default=650)
    p.add_argument('--checkpoint',default=None)
    p.add_argument('--output',default=None)
    args=p.parse_args()
    if args.checkpoint is None:args.checkpoint=f'checkpoints/v58_verifier_seed{args.seed}.pt'
    if args.output is None:args.output=f'results_v58/train_seed{args.seed}.json'
    train(**vars(args))
