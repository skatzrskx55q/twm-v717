"""Synthetic evidence/task generation (TRAINING AND EVALUATION ONLY).

The truth labels and generator mechanics are NOT imported by inference code.
Shared relation labels within each episode are arbitrary strings; object IDs and
world graph layouts are independently regenerated per observation and target.
"""
from __future__ import annotations
from dataclasses import dataclass
import random
from twm.schema import Action, Atom, Rule, World
from twm_v27.model import Observation

@dataclass(frozen=True)
class RemoteTrial:
    observations: tuple[Observation, ...]
    target: World
    target_action: Action
    truth: World
    causal: frozenset[tuple[str,Atom]]  # training/eval ONLY; source-first positive labels
    hops: int
    difficulty: str
    target_valid: bool


def make_remote_trial(rng:random.Random, split='train', hops:int=3,
                      distractors:int=2, pairs:int=3, noise:int=3,
                      difficulty:str='paired', effect_count:int=2,
                      invalid:bool=False)->RemoteTrial:
    """Generate independent action/control pairs, each with independently named nodes.

    Both arms of pair share the SAME pre-state and environment noise (a public
    matched control experiment). Nuisance effects that differ across action and
    control may be introduced with `imperfect`; these are NOT distinguishable
    causally without extra assumptions and are included as a stress test.
    """
    if not 1<=hops<=9 or not 1<=pairs<=7 or not 0<=distractors<=5:
        raise ValueError('hops/pairs/distractors out of range')
    if difficulty not in ('paired','imperfect','unpaired'):
        raise ValueError('Unknown evidence regime')
    opaque=lambda prefix: f'{split}_{prefix}_{rng.getrandbits(61):016x}'
    action_label=opaque('action');condition=opaque('condition')
    edge_labels=[opaque(f'edge{i}') for i in range(hops)]
    directions=[bool(rng.getrandbits(1)) for _ in range(hops)]
    # Effects are new named relations; not supplied by public rules.
    changes=[('add',opaque('effect_A'),(0,)),('remove',opaque('effect_B'),(0,1))]
    changes=changes[:effect_count]
    noises=[('add',opaque(f'noise{i}'),(0,)) for i in range(noise)]

    def create_world(tag, with_condition=True):
        root=opaque(f'{tag}_root'); tool=opaque(f'{tag}_tool')
        nodes=[root]+[opaque(f'{tag}_path{j}') for j in range(hops)]
        types={root:'actor',tool:'tool'}
        for j,obj in enumerate(nodes[1:]):types[obj]='endpoint' if j==hops-1 else 'intermediate'
        facts=set()
        if with_condition: facts.add(Atom(condition,(root,)))
        for j,pred in enumerate(edge_labels):
            u,v=nodes[j],nodes[j+1]
            facts.add(Atom(pred,(v,u) if directions[j] else (u,v)))
        for i in range(distractors):
            decoys=[root]+[opaque(f'{tag}_decoy{i}_{j}') for j in range(hops)]
            for j,obj in enumerate(decoys[1:]):types[obj]='endpoint' if j==hops-1 else 'intermediate'
            for j,pred in enumerate(edge_labels):
                u,v=decoys[j],decoys[j+1]
                if j==hops-1:
                    if i%2==0: pred=opaque(f'bad_edge_{i}')
                    else: u,v=v,u
                if directions[j]:u,v=v,u
                facts.add(Atom(pred,(u,v)))
        # An unrelated endpoint with the same type as the true target.
        extra=opaque(f'{tag}_unrelated');types[extra]='endpoint'
        for op,pred,roles in changes:
            if op=='remove':
                args=tuple([nodes[-1],tool][ix] for ix in roles)
                facts.add(Atom(pred,args))
        for _,pred,roles in noises:
            # Nuisances also address remote objects, so syntax cannot identify them.
            pass
        rule=Rule(action_label,('x','y'),(Atom(condition,('x',)),),(),())
        return World(types,frozenset(facts),{action_label:rule}),Action(action_label,(root,tool)),nodes[-1],tool

    def atom(spec,end,tool):
        op,pred,roles=spec
        return Atom(pred,tuple([end,tool][ix] for ix in roles))

    observations=[]
    first_true=()  # filled using first acted source world
    for pair in range(pairs):
        before,action,end,tool=create_world(f'obs{pair}')
        common={atom(x,end,tool) for x in noises if rng.random()<.64}
        control_facts=set(before.facts)|common
        acted_facts=set(control_facts)
        for spec in changes:
            a=atom(spec,end,tool)
            if spec[0]=='add':acted_facts.add(a)
            else:acted_facts.discard(a)
        # Moderate action-correlated nuisance in imperfect (unidentifiable on small data).
        if difficulty=='imperfect':
            for spec in noises:
                if rng.random()<.45:acted_facts.add(atom(spec,end,tool))
        if pair==0:
            first_true=tuple((op,atom((op,pred,roles),end,tool)) for op,pred,roles in changes)
        group=pair if difficulty!='unpaired' else None
        observations.append(Observation(before,before.with_facts(control_facts),action,False,group))
        observations.append(Observation(before,before.with_facts(acted_facts),action,True,group))
    target,action,end,tool=create_world('target',with_condition=not invalid)
    truth_facts=set(target.facts)
    if not invalid:
        for spec in changes:
            a=atom(spec,end,tool)
            if spec[0]=='add':truth_facts.add(a)
            else:truth_facts.discard(a)
    # Matched grouping labels stable through observation reordering.
    return RemoteTrial(tuple(observations),target,action,target.with_facts(truth_facts),
                       frozenset(first_true),hops,difficulty,not invalid)
