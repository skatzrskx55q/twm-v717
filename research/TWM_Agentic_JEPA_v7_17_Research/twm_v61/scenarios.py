"""Synthetic but semantically explicit training/holdout generators."""
from dataclasses import replace
import numpy as np
from .world import NumericWorld, NumericAction, NumericLaw, MAX_STOCK, MAX_AMOUNT, OPS, read_features
from .teacher import transition

def sample(rng, n_min=4, n_max=9, amount_min=1, amount_max=5,
           op=None, desired=None, rare_names=False):
    n=int(rng.integers(n_min,n_max+1))
    actor,src,dst=(int(x) for x in rng.choice(n,size=3,replace=False))
    opcode = str(rng.choice(OPS)) if op is None else op
    amount=int(rng.integers(amount_min,amount_max+1))
    action=NumericAction(actor,src,dst,amount,opcode)
    cap=rng.integers(6,MAX_STOCK+1,size=n).astype(int)
    q=np.array([rng.integers(0,c+1) for c in cap],dtype=int)
    law_bits=rng.integers(0,2,size=3).astype(bool)
    requirements=NumericLaw(*[bool(x) for x in law_bits])
    # Independently choose raw edge facts. Desired-valid scenes force
    # satisfiable underlying state, while negative scenes force one failure.
    rel=[bool(rng.integers(0,2)) for _ in range(3)]
    if desired is None: desired=bool(rng.random()<0.52)
    if desired:
        rel=[True if required else present for present,required in zip(rel,law_bits)]
        if opcode in ('transfer','consume'):
            q[src]=int(rng.integers(amount,cap[src]+1))
        if opcode in ('transfer','produce'):
            cap[dst]=max(cap[dst],amount)
            q[dst]=int(rng.integers(0,cap[dst]-amount+1))
    else:
        # Ensure exactly one distinguished failed gate; other gates remain
        # variable. The oracle still decides the actual ground-truth result.
        fail=['owner','link','near']
        if opcode in ('transfer','consume'):fail.append('source')
        if opcode in ('transfer','produce'):fail.append('destination')
        failure=str(rng.choice(fail))
        if failure in ('owner','link','near'):
            j=['owner','link','near'].index(failure)
            lb=list(law_bits);lb[j]=True
            requirements=NumericLaw(*[bool(x) for x in lb]);rel[j]=False
        elif failure=='source':
            q[src]=int(rng.integers(0,amount))
        else:
            q[dst]=int(rng.integers(max(0,cap[dst]-amount+1),cap[dst]+1))
    other_edges=[]
    # Distractor links are true independent observed facts. They should not
    # influence the selected action, and indexes/names are randomized.
    for _ in range(max(1,n//2)):
        other_edges.append((int(rng.integers(n)),int(rng.integers(n))))
    own=set(other_edges); links=set(other_edges); nearby=set(other_edges)
    for edges,key,flag in ((own,(actor,src),rel[0]),(links,(src,dst),rel[1]),(nearby,(actor,dst),rel[2])):
        if flag: edges.add(key)
        else: edges.discard(key)
    names=tuple(f'entity_{int(rng.integers(100000,999999))}' for _ in range(n)) if rare_names else ()
    w=NumericWorld(tuple(int(i) for i in q),tuple(int(i) for i in cap),
                   frozenset(own),frozenset(links),frozenset(nearby),names)
    return w,action,requirements

def xy(rng,world_count,n_min=4,n_max=9,amount_min=1,amount_max=5):
    xs,ys,es=[],[],[]
    for _ in range(world_count):
        world,action,law=sample(rng,n_min,n_max,amount_min,amount_max)
        target,event=transition(world,action,law)
        x=read_features(world,action,law)
        deltas=np.asarray(target.stocks)-np.asarray(world.stocks)
        xs.append(x)
        ys.append((deltas+MAX_AMOUNT).astype(np.int64))
        es.append(np.full(len(world.stocks),int(event),dtype=np.int64))
    return np.concatenate(xs),np.concatenate(ys),np.concatenate(es)
