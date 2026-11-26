"""Benchmark-only synthetic mixed worlds. Inference MUST NOT import this module."""
from __future__ import annotations
from dataclasses import dataclass
import random
from twm.schema import World,Atom,Rule
from twm_v28.data import make_remote_trial
from twm_v28.model import V28Predictor

@dataclass(frozen=True)
class MixedTrial:
    observations:tuple
    world:World
    action:object
    truth:World
    rule_only_truth:World
    remote_only_truth:World
    legal:bool
    depth:int


def make_mixed_trial(rng:random.Random,depth:int=4,invalid:bool=False,
                     difficulty='paired',distractors=2)->MixedTrial:
    """Unknown remote effect + separate explicit local effects in SAME action.

    Target truth construction is LABEL GENERATION ONLY. The model receives the
    explicit local rule and source before/after intervention observations; no
    target hidden mapping or target outcome is supplied to inference.
    """
    t=make_remote_trial(rng,split='v31_ood',hops=depth,
                        distractors=distractors,pairs=3,noise=3,
                        difficulty=difficulty,invalid=invalid)
    actor=t.target_action.args[0]
    relation='v31_explicit_new_'+str(rng.getrandbits(30))
    removed='v31_explicit_old_'+str(rng.getrandbits(30))
    facts=set(t.target.facts);facts.add(Atom(removed,(actor,)))
    old_rule=t.target.rules[t.target_action.name]
    r=Rule(old_rule.action,old_rule.params,old_rule.conditions,
           (Atom(relation,(old_rule.params[0],)),),
           (Atom(removed,(old_rule.params[0],)),))
    world=World(dict(t.target.entities),frozenset(facts),
                {**t.target.rules,t.target_action.name:r})
    explicit_facts=set(facts)
    if not invalid:
        explicit_facts.add(Atom(relation,(actor,)))
        explicit_facts.remove(Atom(removed,(actor,)))
    rule_only=world.with_facts(explicit_facts)
    remote_only=world.with_facts(facts | (t.truth.facts-t.target.facts) - (t.target.facts-t.truth.facts))
    both=set(rule_only.facts)
    if not invalid:
        both.update(t.truth.facts-t.target.facts)
        both.difference_update(t.target.facts-t.truth.facts)
    return MixedTrial(t.observations,world,t.target_action,
                      world.with_facts(both),rule_only,remote_only,
                      not invalid,depth)
