"""Synthetic generator and held-out labels ONLY for v3.9 training/evaluation.

NEVER imported by twm_v39.model. True target outcomes constructed exclusively
here and never passed to prediction functions.
"""
from __future__ import annotations
from dataclasses import dataclass
import random
from twm.schema import World,Action,Atom
from twm_v38.data import generate
from twm_v38.model import MODES,TABLE

@dataclass
class TransferTask:
    observations: tuple
    target: World
    action: Action
    contexts: tuple[str,str]
    truth: World
    correct_effect_target: str
    hops: int
    mode: tuple
    family: str
    labels: tuple[int,...]


def make_transfer(seed:int, *, hops=4, effects=3, distractors=2,
                  family='binary',noise=0., mode=(True,False,True)):
    """Different target topology and fresh entity IDs; shared opaque edge labels.

    `broken`: last relation deliberately missing, so correct answer would be
    unidentifiable from local evidence; no gold state claim is made for it.
    `tied`: duplicate full backbone, yielding two observationally equivalent
    endpoints; model should abstain rather than guess one.
    """
    if not 1<=hops<=9 or not 1<=effects<=10:raise ValueError('Unsupported generator shape')
    if family not in ('binary','ternary','quaternary','broken','tied','reversed','fork'):
        raise ValueError('Unknown test family')
    if mode not in MODES:raise ValueError('Unknown requested mode')
    r=random.Random(seed*8731+879)
    source=generate(seed,n_effects=effects,chain_len=hops,noise=noise)
    arity={'binary':2,'ternary':3,'quaternary':4,'broken':2,'tied':2,'reversed':2,'fork':2}[family]
    def make_nary_world(w,tag):
        if arity==2:return w
        entities=dict(w.entities);facts=set()
        for atom in w.facts:
            if atom.pred.startswith('wire_'):
                aux=tuple(f'{tag}_aux_{atom.pred}_{k}' for k in range(arity-2))
                for x in aux:entities[x]='aux'
                facts.add(Atom(atom.pred,(atom.args[0],*aux,atom.args[1])))
            else:facts.add(atom)
        return World(entities,frozenset(facts),{})
    # All 8 source modes are measured; v3.8 causal network never sees target truth.
    source_obs=[]
    for i,m in enumerate(MODES):
        o=source.trial(m,repeat=i+300)
        # Context markers live at the action root in BOTH domains. Otherwise
        # unary context atoms would leak the correct remote endpoint in target,
        # invalidating the graph-identification experiment.
        from twm_v34.induce import Observation
        def move_context(w):
            atoms={a for a in w.facts if a.pred not in source.ctx}
            for p in source.ctx:
                if any(a.pred==p for a in w.facts):atoms.add(Atom(p,(source.action.args[0],)))
            return w.with_facts(atoms)
        o=Observation(move_context(o.before),o.action,move_context(o.after),o.attempted,o.succeeded)
        if arity>2:
            from twm_v34.induce import Observation
            o=Observation(make_nary_world(o.before,'source'),o.action,
                          make_nary_world(o.after,'source'),o.attempted,o.succeeded)
        source_obs.append(o)
    root=f'target_root_{seed}'
    main=[root]+[f'target_node_{seed}_{i}' for i in range(1,hops+1)]
    entities={x:('component' if i==0 else 'component') for i,x in enumerate(main)}
    relations=[]
    def edge(label,left,right,path,ix):
        if arity==2:return Atom(label,(left,right))
        aux=tuple(f'{path}_aux_{ix}_{j}' for j in range(arity-2))
        entities.update({x:'aux' for x in aux})
        return Atom(label,(left,*aux,right))
    for i in range(hops):
        if family=='broken' and i==hops-1:continue
        if family=='reversed' and i==hops-1:
            relations.append(edge(f'wire_{seed}_{i}',main[i+1],main[i],'main',i))
        else:relations.append(edge(f'wire_{seed}_{i}',main[i],main[i+1],'main',i))
    for d in range(distractors):
        alt=[root]+[f'target_decoy_{seed}_{d}_{i}' for i in range(1,hops+1)]
        for x in alt[1:]:entities[x]='component'
        for i in range(hops):
            label=f'wire_{seed}_{i}'
            if i==hops-1:label=f'distractor_{seed}_{d}_last'
            relations.append(edge(label,alt[i],alt[i+1],f'decoy{d}',i))
    if family=='fork':
        # Extra off-route graph edges in a test-only topology.
        for d in range(3):
            obj=f'fork_{seed}_{d}'
            entities[obj]='component'
            relations.append(edge(f'wire_{seed}_{r.randrange(hops)}',root,obj,f'fork{d}',0))
    if family=='tied':
        alt=[root]+[f'target_twin_{seed}_{i}' for i in range(1,hops+1)]
        for x in alt[1:]:entities[x]='component'
        for i in range(hops):relations.append(edge(f'wire_{seed}_{i}',alt[i],alt[i+1],'twin',i))
    # Explicit target context is read from target facts, not supplied to predictor.
    facts=set(relations)
    for pred,on in zip(source.ctx,mode[1:]):
        if on:facts.add(Atom(pred,(root,)))
    target=World(entities,frozenset(facts),{})
    action=Action(source.action.name,(root,))
    future=set(facts)
    for effect,label in zip(source.effects,source.labels):
        if TABLE[label][MODES.index(mode)]:
            future.add(Atom(effect.pred,(main[-1],)))
    truth=target.with_facts(future)
    return TransferTask(tuple(source_obs),target,action,source.ctx,truth,main[-1],
                        hops,mode,family,source.labels)
