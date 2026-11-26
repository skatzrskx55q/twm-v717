"""TWM v3.2: learned evidence gate in front of pretrained neural transitions.

No input completeness mode. Only observable public facts, source intervention
observations, explicit rules, and trained neural checkpoint. The v3.0 network
predicts legality/declared edits; v2.8 predicts additional observed effects.
The new gate selects merge / explicit-provisional / abstain. There remain
CONSERVATIVE representation-contract constraints; the gate does NOT discover
unidentifiable hidden completeness or novel physical laws.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional,Sequence
from twm.schema import Atom,World,Action
from twm_v27.model import Observation
from twm_v31.hybrid import HybridTransition,HybridResult,load as load_previous
from twm_v30.model import predict as rule_predict
from .gate import EvidenceGate,MERGE,RULE_ONLY,ABSTAIN,ACTIONS,load as load_gate

@dataclass(frozen=True)
class V32Step:
    state:World
    status:str
    valid:Optional[bool]
    audit:dict

class LearnedTransition:
    def __init__(self, previous:HybridTransition, gate:EvidenceGate,
                 min_confidence:float=.75):
        self.previous=previous
        self.gate=gate.eval()
        self.min_confidence=min_confidence

    @staticmethod
    def _delta(before,after):
        return frozenset(after.facts-before.facts),frozenset(before.facts-after.facts)

    def predict(self,world:World,action:Action,
                observations:Sequence[Observation]=())->V32Step:
        rule=world.rules.get(action.name)
        if rule is None or len(rule.params)!=len(action.args):
            # Without explicitly declared preconditions, demonstrations of
            # successful actions do NOT prove legality in target world.
            return V32Step(world.copy(),'unknown_action',None,{'reason':'no applicable declared rule'})
        explicit=rule_predict(self.previous.rule_model,world,action)
        if not explicit.valid:
            return V32Step(world.copy(),'invalid_action',False,
                           {'rule_validity_probability':explicit.probability})
        if any(o.action.name!=action.name or len(o.action.args)!=len(action.args)
               for o in observations):
            return V32Step(world.copy(),'incompatible_observations',True,{})
        decision,probs,features=self.gate.decide(world,action,observations,self.min_confidence)
        audit={'gate_probabilities':dict(zip(ACTIONS,probs)),
               'gate_decision':ACTIONS[decision],
               'rule_validity_probability':explicit.probability,
               'gate_input':features}
        if decision==ABSTAIN:
            return V32Step(world.copy(),'insufficient_evidence',True,audit)
        if decision==RULE_ONLY:
            # This is provisional. Observations did not justify extras, but
            # nothing proves that undisclosed additional effects do not exist.
            return V32Step(explicit.state,'rule_only_provisional',True,audit)
        observed_state,_,diagnostics=self.previous.empirical_model.predict_audited(
            observations,world,action)
        audit['empirical']=diagnostics
        if diagnostics['status']!='complete':
            return V32Step(world.copy(),'empirical_'+diagnostics['status'],True,audit)
        a,d=self._delta(world,observed_state)
        # Contradicting predicted edits to the same atom cannot be resolved
        # without sufficient evidence. Abstain rather than silently override.
        ra,rd=self._delta(world,explicit.state)
        if (a & rd) or (d & ra):
            audit['reason']='predicted effects conflict on identical atoms'
            return V32Step(world.copy(),'conflicting_effects',True,audit)
        new_facts=(set(explicit.state.facts)|a)-d
        result=world.with_facts(new_facts)
        return V32Step(result,'complete',True,audit)


def load(checkpoints='checkpoints',confidence=.75)->LearnedTransition:
    root=Path(checkpoints)
    old=load_previous(str(root),selector_variant='v28')
    return LearnedTransition(old,load_gate(str(root/'twm_v32_gate.pt')),confidence)
