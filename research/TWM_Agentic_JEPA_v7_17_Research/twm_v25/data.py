"""Training/evaluation ONLY synthetic multi-hop demonstration tasks.

Hidden transition labels originate in twm_v23.data. This module alters the
public before/after graph consistently and adds a causal delta on a non-action
object. No instance of this module is imported by twm_v24.model at inference.
"""
from __future__ import annotations
import random
from twm.schema import Atom
from twm_v23.data import Task,episode,symbol
from twm_v23.types import Demonstration


def multi_hop_episode(rng:random.Random, split='train', hops=2,
                      distractors=2, reverse=None, valid=True)->Task:
    if not 1<=hops<=10: raise ValueError('1..10 hops supported by generator')
    if not 0<=distractors<=6: raise ValueError('0..6 distractors')
    base=episode(rng,split=split,arity=rng.choice((2,3,4)),
                 add_count=rng.randint(1,3),remove_count=rng.randint(1,3),
                 noise_count=rng.randint(0,4),valid=valid)
    b=base.demonstration.before.copy()
    a=base.demonstration.after.copy()
    t=base.target.copy()
    truth=base.truth.copy()
    # Relation vocabulary is fresh each task, never tied to words or fixed IDs.
    labels=[symbol(rng,'edge_'+str(k),split) for k in range(hops)]
    directions=[bool(rng.getrandbits(1)) for k in range(hops)] if reverse is None else [reverse]*hops
    roots=(base.demonstration.action.args[0],base.action.args[0])
    routes=[]
    for side,root in [('source',roots[0]),('target',roots[1])]:
        nodes=[root]+[symbol(rng,f'{side}_path_{j}',split) for j in range(1,hops+1)]
        routes.append(nodes)
        for j,node in enumerate(nodes[1:],start=1):
            typ='attached' if j==hops else 'intermediate'
            (b if side=='source' else t).entities[node]=typ
            if side=='source': a.entities[node]=typ
            else:truth.entities[node]=typ
        edges=set()
        for j,pred in enumerate(labels):
            p,q=nodes[j],nodes[j+1]
            edges.add(Atom(pred,(q,p) if directions[j] else (p,q)))
        if side=='source':
            b=b.with_facts(b.facts|edges);a=a.with_facts(a.facts|edges)
        else:
            t=t.with_facts(t.facts|edges);truth=truth.with_facts(truth.facts|edges)
    end_s,end_t=routes[0][-1],routes[1][-1]
    effect=Atom(symbol(rng,'remote_effect',split),(end_s,))
    a=a.with_facts(a.facts|{effect})
    truth=truth.with_facts(truth.facts|{Atom(effect.pred,(end_t,))} if valid else truth.facts)
    # Distractor branches in target: same prefix of edge labels, mismatching
    # LAST edge label or orientation. They look nearly correct locally.
    for i in range(distractors):
        chain=[roots[1]]+[symbol(rng,f'target_decoy{i}_{k}',split) for k in range(hops)]
        for j,node in enumerate(chain[1:],1):
            t.entities[node]='attached' if j==hops else 'intermediate'
            truth.entities[node]=t.entities[node]
        edges=set()
        for j,label in enumerate(labels):
            u,v=chain[j],chain[j+1]
            pred=label
            invert=directions[j]
            if j==hops-1:
                if i%2==0:pred=symbol(rng,'decoy_last_label',split)
                else:invert=not invert
            edges.add(Atom(pred,(v,u) if invert else (u,v)))
        t=t.with_facts(t.facts|edges);truth=truth.with_facts(truth.facts|edges)
    # Additional unaligned objects that happen to match endpoint types.
    for i in range(distractors):
        stray=symbol(rng,'unlinked',split)
        t.entities[stray]='attached';truth.entities[stray]='attached'
    # In invalid worlds no causal edits, including the remote effect.
    demo=Demonstration(b,base.demonstration.action,a)
    alignment={**base.alignment,end_s:end_t}
    return Task(demo,t,base.action,truth,valid,
                base.causal_source_atoms|{effect},split,alignment)
