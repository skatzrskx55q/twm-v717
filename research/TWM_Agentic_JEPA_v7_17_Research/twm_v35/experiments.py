"""Active, resettable counterfactual probes for newly induced rules.

No oracle in this module. A probe *suggests* a prepared starting world and
an action; only an external environment can deliver its true outcome.
A frozen neural transition predicts what each candidate hypothesis implies.
Probe selection and Bayesian bookkeeping are classical control algorithms,
not falsely labeled as a learned neural exploration policy.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
import math
from twm.schema import Action,Atom,World
from twm_v30.model import predict as neural_transition
from twm_v34.induce import Observation,ground
from twm_v33.active import Outcome,entropy

@dataclass(frozen=True)
class ProbeSpec:
    name: str
    initial: World
    action: Action
    cost: float = 1.0

@dataclass
class Choice:
    status: str
    probe: ProbeSpec | None
    information_bits: float
    candidate_count: int
    distribution: tuple[float,...]


def make_probes(observations, candidates, max_probes=14):
    """Create interventions from candidate preconditions, not hidden truth.

    Assumes the test environment supports resets and synthetically setting
    the named facts. Without that capability, suggested probes aren't
    automatically executable.
    """
    if not observations or not candidates: return []
    first=next((x for x in observations if x.attempted and x.succeeded),None)
    if first is None:return []
    original=set(first.before.facts)
    action=first.action
    guards=sorted({ground(g,action) for r in candidates for g in r.conditions})
    removable=sorted({ground(g,action) for r in candidates for g in r.removals})
    additions=sorted({ground(g,action) for r in candidates for g in r.additions})
    # Prepare candidates' possible removal targets, keeping addition targets absent.
    full=(original | set(guards) | set(removable)) - set(additions)
    variants=[('all_conditions',set(full),1.)]
    for i,g in enumerate(guards):
        variant=set(full);variant.discard(g)
        variants.append((f'without_guard_{i}',variant,1.1))
    for i,g in enumerate(guards):
        variant=set(original);variant.add(g)
        variants.append((f'with_guard_{i}',variant,1.1))
    variants.append(('as_observed',set(original),1.))
    result=[];seen=set()
    for name,facts,cost in variants:
        frozen=frozenset(facts)
        if frozen in seen: continue
        seen.add(frozen)
        result.append(ProbeSpec(name,World(first.before.entities,frozen,{}),action,cost))
    return result[:max_probes]


class CounterfactualExplorer:
    def __init__(self,transition_model,candidates,probes,noise=.02):
        if len(candidates)<2:raise ValueError('Need competing hypotheses')
        if not probes:raise ValueError('Need available probes')
        self.transition=transition_model
        self.candidates=tuple(candidates)
        self.probes=tuple(probes)
        self.belief=[1/len(candidates)]*len(candidates)
        self.noise=noise
        self.used=set()
        self.history=[]
        self.cache={}

    def predict_probe(self,probe):
        if probe.name not in self.cache:
            out=[]
            for rule in self.candidates:
                world=World(probe.initial.entities,probe.initial.facts,{rule.action:rule})
                out.append(Outcome.from_prediction(neural_transition(self.transition,world,probe.action)))
            self.cache[probe.name]=tuple(out)
        return self.cache[probe.name]

    def information(self,probe):
        distribution=defaultdict(float)
        for prediction,p in zip(self.predict_probe(probe),self.belief):
            distribution[prediction]+=p
        return entropy(list(distribution.values()))

    def suggest(self,method='information'):
        probes=[p for p in self.probes if p.name not in self.used]
        if not probes:return Choice('no_available_probe',None,0.,len(self.candidates),tuple(self.belief))
        if method=='information':
            probe=max(probes,key=lambda p:(self.information(p)/p.cost,self.information(p),-p.cost))
        elif method=='first':
            probe=probes[0]
        else:raise ValueError('Unknown policy')
        information=self.information(probe)
        if information<1e-9:return Choice('unidentifiable',None,0.,len(self.candidates),tuple(self.belief))
        return Choice('informative',probe,information,len(self.candidates),tuple(self.belief))

    def observe(self,probe,outcome:Outcome):
        if probe.name not in {p.name for p in self.probes}:raise ValueError('Unknown probe')
        if probe.name in self.used:raise ValueError('Probe already used')
        if not isinstance(outcome,Outcome):raise TypeError('Need external observed Outcome')
        possibilities=self.predict_probe(probe)
        same=[x==outcome for x in possibilities]
        if not any(same):
            self.history.append({'probe':probe.name,'status':'model_mismatch'})
            return 'model_mismatch'
        unique=len(set(possibilities))
        fail=self.noise/max(1,unique-1)
        posterior=[p*((1-self.noise) if good else fail)
                   for p,good in zip(self.belief,same)]
        total=sum(posterior)
        self.belief=[p/total for p in posterior]
        self.used.add(probe.name)
        self.history.append({'probe':probe.name,'status':'updated',
                             'entropy_bits':entropy(self.belief)})
        return 'updated'
