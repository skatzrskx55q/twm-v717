"""Classical non-neural comparator. NEVER used inside neural prediction.

Reads outcomes of already measured interventions and performs exact graph joins.
Can match all 256 three-input Boolean functions after all eight interventions;
no claim of neural superiority should ignore this simple control.
"""
from __future__ import annotations
from dataclasses import dataclass
from twm.schema import Atom
from twm_v39.baselines import match_objects
from .model import collect,MODES

@dataclass
class EmpiricalResult:
    world:object
    status:str
    applied:int


def predict(observations,target,action,contexts,attempted=True):
    ev=collect(observations,contexts)
    mode=(bool(attempted),*[any(f.pred==p for f in target.facts) for p in contexts])
    k=MODES.index(mode)
    if not ev.templates:return EmpiricalResult(target.copy(),'no_observed_effects',0)
    selected=[]
    for temp,cnt in zip(ev.templates,ev.counts):
        yes,n=cnt[k]
        if n==0:return EmpiricalResult(target.copy(),'insufficient_evidence',0)
        if yes/n>.5:selected.append(temp)
    facts=set(target.facts);applied=0
    source=observations[0]
    anchors=dict(zip(source.action.args,action.args))
    for op,atom in selected:
        dest=[]
        for a in atom.args:
            if a in anchors:dest.append(anchors[a]);continue
            candidates=match_objects(source.before,source.action,target,action,a)
            if len(candidates)!=1:
                return EmpiricalResult(target.copy(),'partial_abstention',0)
            dest.append(next(iter(candidates)))
        grounded=Atom(atom.pred,tuple(dest))
        if op=='add':facts.add(grounded)
        else:facts.discard(grounded)
        applied+=1
    return EmpiricalResult(target.with_facts(facts),'complete',applied)
