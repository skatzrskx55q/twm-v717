"""TRAIN/EVALUATION ONLY. Oracle labels never enter the induction-time input.

Each episode hides its generating rule. Observations have empty world.rules;
true rules and counterfactual oracle transitions are held separately by Episode.
"""
from __future__ import annotations
from dataclasses import dataclass
import random
from twm.schema import Atom,Action,Rule,World
from twm.oracle import step
from .induce import Observation,VARIABLES

@dataclass
class Episode:
    observations:list[Observation]
    truth:Rule
    held_out:list[tuple[World,Action,World,bool]]


def generate(seed:int, challenge=False, n_success=4, n_failure=3,
             n_controls=3, correlated_noise=False, long_effects=False, force_arity=None):
    rng=random.Random(seed)
    n=force_arity if force_arity is not None else ((3 if seed%3 else 4) if challenge else rng.choice((1,2)))
    if not 1<=n<=4:raise ValueError('Unsupported arity')
    params=VARIABLES[:n]
    code=f'world_{seed}_'
    condition_count=(2 if challenge or seed%2==0 else 1)
    conditions=tuple(Atom(f'{code}guard{j}',
        (params[j%n],params[(j+1)%n]) if challenge else (params[j%n],))
        for j in range(condition_count))
    ea=tuple(params) if challenge else (params[-1],)
    additions=[Atom(f'{code}effectA',ea)]
    removals=[]
    # Observed deltas can contain multiple effects, including removals.
    if long_effects:
        additions.append(Atom(f'{code}effectB',tuple(reversed(ea))))
        removals.append(Atom(f'{code}loaded',(params[0],)))
    elif seed%3==0:
        additions.append(Atom(f'{code}effectB',tuple(reversed(ea))))
    elif seed%3==1:
        removals.append(Atom(f'{code}loaded',(params[0],)))
    rule=Rule(f'{code}act',params,conditions,tuple(additions),tuple(removals))

    def hidden_public(w):
        return World(dict(w.entities),frozenset(w.facts),{})

    def make(k:int, mode:str):
        names=tuple(f'{code}{mode}{k}_participant{j}' for j in range(n))
        extra=f'{code}{mode}{k}_other'
        mapping=dict(zip(params,names))
        def grounded(a):return Atom(a.pred,tuple(mapping[x] for x in a.args))
        facts=set(grounded(c) for c in conditions)
        if mode=='failure': facts.discard(grounded(conditions[k%len(conditions)]))
        facts.update(grounded(a) for a in removals)
        # Same predicate across observations: background isn't hidden by renaming.
        for j in range(5 if challenge else 3):
            if rng.random()<.54:
                facts.add(Atom(f'{code}background{j}',(names[j%n],)))
        before_oracle=World({x:'machine' for x in (*names,extra)},frozenset(facts),{rule.action:rule})
        action=Action(rule.action,names)
        if mode=='control':
            after_oracle=before_oracle.copy(); attempted=False;success=None
        else:
            after_oracle,success=step(before_oracle,action)
            attempted=True
        post=set(after_oracle.facts)
        # Ambient changes happen regardless of action. Their names can repeat.
        if rng.random()<(.82 if correlated_noise and mode=='success' else .43):
            post.add(Atom(f'{code}weather{k%5}',(names[0],)))
        if rng.random()<.3:
            post.add(Atom(f'{code}ambient',(names[-1],)))
        if rng.random()<.20:
            post.add(Atom(f'{code}unrelated',(extra,)))
        if correlated_noise and mode=='success' and rng.random()<.78:
            post.add(Atom(f'{code}confounded',(names[-1],)))
        o=Observation(hidden_public(before_oracle),action,
                      hidden_public(before_oracle.with_facts(post)),attempted,success)
        return o,hidden_public(before_oracle),action,hidden_public(after_oracle),success

    observations=[]
    for k in range(n_success):observations.append(make(k,'success')[0])
    for k in range(n_failure):observations.append(make(k,'failure')[0])
    for k in range(n_controls):observations.append(make(k,'control')[0])
    held=[]
    for k in range(4):
        _,before,action,after,valid=make(1000+k,'success' if k%2==0 else 'failure')
        held.append((before,action,after,valid))
    rng.shuffle(observations)
    return Episode(observations,rule,held)
