"""SYNTHETIC TRAINING / EVALUATION ORACLE ONLY. Never imported for inference.

World has several relays. The action is on the root; effects occur at a remote
terminal object. This setup tests distal observations, NOT graph alignment.
"""
from __future__ import annotations
from dataclasses import dataclass
import random
from twm.schema import Atom,Action,World
from twm_v34.induce import Observation
from .model import MODES,TABLE

@dataclass
class FactorWorld:
    seed:int
    labels:tuple
    action:Action
    entities:dict
    ctx:tuple
    effects:tuple
    base_facts:frozenset
    noise:float=0.

    def trial(self,mode,repeat=0):
        """External observation for benchmarking. Never called by the neural planner."""
        if mode not in MODES:raise ValueError('Invalid experiment')
        rng=random.Random(self.seed*99001+repeat*1327+MODES.index(mode)*57)
        facts=set(self.base_facts)
        for pred,active in zip(self.ctx,mode[1:]):
            if active:
                # Context may be on any remote node, not an action participant.
                place=next(x.args[0] for x in self.effects if x.pred.startswith('fx_'))
                facts.add(Atom(pred,(place,)))
        before=World(dict(self.entities),frozenset(facts),{})
        after=set(facts)
        ix=MODES.index(mode)
        for atom,lab in zip(self.effects,self.labels):
            fired=TABLE[lab][ix]
            if rng.random()<self.noise:fired=1-fired
            if fired:after.add(atom)
        return Observation(before,self.action,World(dict(self.entities),frozenset(after),{}),mode[0],True if mode[0] else None)

    def passive(self):
        return [self.trial((False,False,False),100),self.trial((False,False,False),101),
                self.trial((True,True,True),102),self.trial((True,True,True),103)]


def generate(seed,n_effects=6,chain_len=3,noise=0.):
    if n_effects<1 or not 1<=chain_len<=9:raise ValueError('Shape out of bounds')
    rng=random.Random(seed)
    ids=[f'object_{seed}_{i}' for i in range(chain_len+1)]
    entities={x:'component' for x in ids}
    predicates=[f'wire_{seed}_{i}' for i in range(chain_len)]
    # The graph is observable but fixed in this experiment; no graph solver
    # receives the hidden effects or their labels.
    graph={Atom(p,(ids[i],ids[i+1])) for i,p in enumerate(predicates)}
    # Distractors are not active interventions.
    for j in range(5):
        entity=ids[rng.randrange(len(ids))]
        graph.add(Atom(f'noise_relation_{seed}_{j}',(entity,)))
    labels=list(range(len(TABLE)))
    labels=[rng.choice(labels) for _ in range(n_effects)]
    ctx=(f'condition_c1_{seed}',f'condition_c2_{seed}')
    effects=tuple(Atom(f'fx_{seed}_{i}',(ids[-1],)) for i in range(n_effects))
    return FactorWorld(seed,tuple(labels),Action(f'test_{seed}',(ids[0],)),
                       entities,ctx,effects,frozenset(graph),noise)
