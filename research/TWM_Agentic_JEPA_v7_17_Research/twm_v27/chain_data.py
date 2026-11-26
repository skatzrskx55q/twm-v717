"""EVALUATION/GENERATOR ONLY: correlated multi-observation causal chain.
Unobserved causal templates and truth trajectory MUST NEVER be imported by
v2.7 model/rollout modules or shown to neural inference.
"""
from dataclasses import dataclass
import random
from twm.schema import Atom, Action, Rule, World
from .model import Observation
from .rollout import EvidenceRequest

@dataclass(frozen=True)
class Chain:
    initial: World
    requests: tuple[EvidenceRequest,...]
    truths: tuple[World,...]


def chain_episode(rng:random.Random, length=4, n_pairs=4):
    if not 2<=length<=10:raise ValueError(length)
    root=f'root_{rng.getrandbits(48):012x}'
    names=[f'act_{i}_{rng.getrandbits(48):012x}' for i in range(length)]
    predicates=[f'flag_{i}_{rng.getrandbits(48):012x}' for i in range(length+1)]
    params=('x',)
    rules={name:Rule(name,params,(Atom(predicates[j],params),),(),()) for j,name in enumerate(names)}
    initial=World({root:'actor'},frozenset({Atom(predicates[0],(root,))}),rules)
    requests=[];truths=[];current=initial
    for j,name in enumerate(names):
        evidence=[]
        for k in range(n_pairs):
            obj=f'source_{j}_{k}_{rng.getrandbits(48):012x}'
            act=Action(name,(obj,))
            background=f'incident_{j}_{k}_{rng.getrandbits(44):011x}'
            before=World({obj:'actor'},frozenset({Atom(predicates[j],(obj,))}),{name:rules[name]})
            # Same spontaneous event happens in both members of each matched pair.
            incidental=Atom(background,(obj,))
            control=before.with_facts(set(before.facts)|{incidental})
            treated=before.with_facts({Atom(predicates[j+1],(obj,)),incidental})
            evidence.extend([Observation(before,control,act,False,group_id=k),
                             Observation(before,treated,act,True,group_id=k)])
        rng.shuffle(evidence)
        requests.append(EvidenceRequest(tuple(evidence),Action(name,(root,)),tag=f'stage_{j}'))
        # Label generation only: no truth used at inference.
        facts=set(current.facts)
        facts.discard(Atom(predicates[j],(root,)))
        facts.add(Atom(predicates[j+1],(root,)))
        current=current.with_facts(facts)
        truths.append(current)
    return Chain(initial,tuple(requests),tuple(truths))
