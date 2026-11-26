"""Non-mutating bridge from real TWM World/Atom demonstrations into the v4.1 pilot.

There is deliberately NO hidden graph search or effect application. Inferences
about unseen contexts are PROPOSALS about OBSERVED effect template kinds, not
certified future states. A separately trained graph aligner is required before
a remote source Atom can be grounded into an unrelated target world.
"""
from __future__ import annotations
from dataclasses import dataclass
from twm.schema import World,Action,validate_world
from .model import NeuralCompositionalPredictor

@dataclass(frozen=True)
class EffectProposal:
    source_operation: str
    source_atom: object
    probability: float
    status: str

@dataclass(frozen=True)
class ProposalResult:
    proposals: tuple[EffectProposal,...]
    target_unmodified: World
    status: str
    conditions: tuple


def propose_effects(model:NeuralCompositionalPredictor, observations, target:World,
                    action:Action, contexts, *, target_attempted=True):
    """observations = ((attempted:bool, Demonstration),...)"""
    validate_world(target,action)
    contexts=tuple(contexts)
    if not 1<=len(contexts)<=7 or len(set(contexts))!=len(contexts):
        raise ValueError('Requires 1-7 distinct context predicates')
    observations=tuple(observations)
    if len(observations)<2:raise ValueError('At least 2 demonstrations required')
    signature=(action.name,len(action.args))
    xs=[];deltas=[]
    for attempted,o in observations:
        if (o.action.name,len(o.action.args))!=signature:
            raise ValueError('Incompatible demonstration action')
        vals=[int(bool(attempted))]+[int(any(f.pred==p for f in o.before.facts)) for p in contexts]
        xs.append(vals)
        changes=({('add',f) for f in o.after.facts-o.before.facts}|
                 {('remove',f) for f in o.before.facts-o.after.facts})
        deltas.append(changes)
    query=[int(bool(target_attempted))]+[int(any(f.pred==p for f in target.facts)) for p in contexts]
    kinds=sorted(set().union(*deltas))
    all_proposals=[]
    for operation,atom in kinds:
        ys=[int((operation,atom) in changes) for changes in deltas]
        prediction=model.propose(xs,ys,query)
        all_proposals.append(EffectProposal(operation,atom,prediction['effect_probability'],
                                            prediction['status']))
    return ProposalResult(tuple(all_proposals),target.copy(),
                          'provisional_not_applied' if kinds else 'no_observed_effects',tuple(query))
