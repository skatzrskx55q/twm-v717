"""Synthetic evaluation/training environment ONLY.

The hidden mechanisms here generate actual measured outcomes. None of this
module is imported by twm_v37.model or twm_v37.active.
"""
from __future__ import annotations
from dataclasses import dataclass
import random
from twm.schema import Atom,Action,World
from twm_v34.induce import Observation
from .model import TRUTH_TABLE,MODES

@dataclass
class InterventionWorld:
    seed:int
    mechanisms:tuple
    action:Action
    entities:dict
    context_predicate:str
    templates:tuple # tuples(direction, ground Atom)
    error_rate:float=0.

    def trial(self, attempted:bool,context:bool,replicate:int=0):
        """Actual toy environment measurement, not exposed to inference."""
        rng=random.Random(self.seed*100003+replicate*919+int(attempted)*51+int(context)*29)
        context_atom=Atom(self.context_predicate,(self.action.args[0],))
        facts={context_atom} if context else set()
        for sign,atom in self.templates:
            if sign=='remove':facts.add(atom)
        for j in range(5):
            if rng.random()<.36:
                facts.add(Atom(f'bg_{self.seed}_{j}',(self.action.args[j%len(self.action.args)],)))
        before=World(dict(self.entities),frozenset(facts),{})
        mode=MODES.index((attempted,context))
        after_facts=set(facts)
        for j,((sign,atom),hyp) in enumerate(zip(self.templates,self.mechanisms)):
            changed=bool(TRUTH_TABLE[hyp][mode])
            if rng.random()<self.error_rate:changed=not changed
            if changed:
                if sign=='add':after_facts.add(atom)
                else:after_facts.discard(atom)
        after=World(dict(self.entities),frozenset(after_facts),{})
        return Observation(before,self.action,after,attempted,True if attempted else None)

    def passive(self,n=2):
        # A and C are perfectly confounded: A=C. All mechanisms indistinguishable.
        return [self.trial(False,False,100+j) for j in range(n)]+[
                self.trial(True,True,200+j) for j in range(n)]


def generate(seed,n_effects=6,arity=3,error_rate=0.,balance=True):
    if not 1<=n_effects<=20 or not 1<=arity<=4:raise ValueError('Bad synthetic shape')
    rng=random.Random(seed)
    names=tuple(f'world{seed}_obj{k}' for k in range(arity))
    entities={name:'part' for name in names}
    action=Action(f'action_{seed}',names)
    # Equal class counts for bigger tasks, no lexical cues to labels.
    mechanisms=list(range(4))*(n_effects//4)+[rng.randrange(4) for _ in range(n_effects%4)] if balance else [rng.randrange(4) for _ in range(n_effects)]
    rng.shuffle(mechanisms)
    templates=[]
    for j in range(n_effects):
        sign='remove' if j%3==1 else 'add'
        n_args=min(arity,1+(j%4))
        indexes=[(j+k)%arity for k in range(n_args)]
        atom=Atom(f'world{seed}_newpred{j}',tuple(names[k] for k in indexes))
        templates.append((sign,atom))
    return InterventionWorld(seed,tuple(mechanisms),action,entities,
                             f'world{seed}_env',tuple(templates),error_rate)
