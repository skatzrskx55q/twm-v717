"""Evaluation-only strong symbolic cross-world causal + graph baseline.

Uses exact syntactic joins on observed source/target relational facts and the
bounded 17-function formula catalogue. Not imported by the neural predictor.
This should be treated as a hard comparator, not a source of hidden truth.
"""
from __future__ import annotations
from collections import deque
from twm.schema import Atom
from twm_v38.model import MODES,TABLE,symbolic_infer
from .model import Prediction


def match_objects(source,action,target,target_action,source_object):
    roots=tuple(zip(action.args,target_action.args))
    agenda=deque(roots);visited=set();queued=set(roots)
    # Finite exhaustive counterpart of recurrent joint-graph propagation.
    source_atoms=[a for a in source.facts if len(a.args)>1]
    target_index={}
    for a in target.facts:
        if len(a.args)>1:
            for pos,obj in enumerate(a.args):
                target_index.setdefault((a.pred,len(a.args),pos,obj),[]).append(a)
    candidates=set()
    while agenda:
        s,t=agenda.popleft()
        queued.discard((s,t))
        if (s,t) in visited:continue
        visited.add((s,t))
        if s==source_object:candidates.add(t)
        for atom in source_atoms:
            for slot,obj in enumerate(atom.args):
                if obj!=s:continue
                for b in target_index.get((atom.pred,len(atom.args),slot,t),()):
                    for u,v in zip(atom.args,b.args):
                        if (u,v) not in visited and (u,v) not in queued:
                            agenda.append((u,v));queued.add((u,v))
    return candidates


def predict(observations,target,action,contexts,attempted=True):
    ev,post=symbolic_infer(observations,contexts)
    mode=(bool(attempted),*[any(f.pred==c for f in target.facts) for c in contexts]);k=MODES.index(mode)
    source=next(o for o in observations if o.attempted and o.succeeded)
    anchored=dict(zip(source.action.args,action.args))
    facts=set(target.facts);abstentions=[];changes=0
    for (op,atom),ps in zip(ev.templates,post):
        chance=sum(p*TABLE[j][k] for j,p in enumerate(ps))
        if chance<.5:continue
        args=[];ok=True
        for src in atom.args:
            if src in anchored:args.append(anchored[src]);continue
            candidates=match_objects(source.before,source.action,target,action,src)
            if len(candidates)!=1:ok=False;break
            args.append(next(iter(candidates)))
        if not ok:abstentions.append(atom);continue
        dest=Atom(atom.pred,tuple(args))
        if op=='add':facts.add(dest)
        else:facts.discard(dest)
        changes+=1
    return Prediction(target.with_facts(facts), 'partial_abstention' if abstentions else 'complete',
                      changes+len(abstentions),changes,tuple(abstentions),{'baseline':'exact graph joins + 17 hypotheses'})
