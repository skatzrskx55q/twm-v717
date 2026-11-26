"""TWM v3.1 — inference-only integration of two pretrained neural modules.

The caller describes whether the current world's action rule is complete or
partial. This is an epistemic contract, NOT a learned semantic distinction.

Complete: v3.0 rule-conditioned learned transition is authoritative.
Partial: v3.0 decides legality and stated edits; v2.8 selects *additional*
effects from randomized observations, grounding remote entities with v2.5.
Unspecified: empirical predictions are conditional on successful execution;
validity remains UNKNOWN because effects alone do not establish preconditions.

Neither oracle nor any synthetic generator is imported at inference. Sparse
state writing is mechanical application of the models' chosen edits. We never
claim that fixed-width predicates/relational syntax are a universal ontology.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence, Literal
from pathlib import Path
from twm.schema import Action, Atom, World, bind_pattern
from twm_v27.model import Observation
from twm_v30.model import RuleConditionedTransition, predict as rule_predict, load as load_rules
from twm_v28.model import V28Predictor, load as load_empirical

Mode=Literal['complete','partial','observed']


@dataclass(frozen=True)
class HybridResult:
    state:World
    valid:Optional[bool]
    status:str
    source:str
    added:frozenset[Atom]
    removed:frozenset[Atom]
    audit:dict
    # When legality is unknown, a conditional estimate may be returned here,
    # but the *committed* state remains unchanged.
    conditional_state:Optional[World]=None


class HybridTransition:
    """Conservative composition of PRETRAINED NEURAL predictors.

    No additional training in this version: it composes frozen v3.0 and v2.8
    checkpoints. Documenting this is essential for experimental integrity.
    """
    def __init__(self,rule_model:RuleConditionedTransition,
                 empirical_model:V28Predictor):
        if empirical_model.validity_predictor is not None:
            raise ValueError("HybridTransition needs empirical validity disabled; rule legality is separately handled")
        self.rule_model=rule_model.eval()
        self.empirical_model=empirical_model

    @staticmethod
    def _deltas(before:World,after:World):
        return frozenset(after.facts-before.facts),frozenset(before.facts-after.facts)

    @staticmethod
    def _rule_effect_atoms(world:World,action:Action):
        rule=world.rules.get(action.name)
        if rule is None or len(rule.params)!=len(action.args):return frozenset()
        # Enumerating the *declared* edited atoms is plumbing; this is not an
        # executor or a check that the rule's preconditions are satisfied.
        return frozenset(bind_pattern(a,rule,action) for a in rule.additions+rule.removals)

    def predict(self,world:World,action:Action,
                observations:Sequence[Observation]=(),mode:Mode='complete') -> HybridResult:
        if mode not in ('complete','partial','observed'):
            raise ValueError(f'Unsupported rule completeness mode: {mode!r}')
        if mode in ('complete','partial'):
            rule=world.rules.get(action.name)
            if mode=='partial' and (rule is None or len(rule.params)!=len(action.args)):
                # Missing is not equivalent to forbidden in an INCOMPLETE rulebook.
                return self.predict(world,action,observations,mode='observed')
            explicit=rule_predict(self.rule_model,world,action)
            if not explicit.valid:
                return HybridResult(world.copy(),False,'invalid_action','explicit_rule',
                                    frozenset(),frozenset(),
                                    {'rule_validity_probability':explicit.probability})
            if mode=='complete':
                adds,dels=self._deltas(world,explicit.state)
                return HybridResult(explicit.state,True,'complete','explicit_rule',adds,dels,
                                    {'rule_validity_probability':explicit.probability,
                                     'observations_ignored_as_rule_is_complete':len(observations)})
            # Partial is an explicit promise that effects beyond rule may exist.
            if not observations:
                return HybridResult(world.copy(),None,'insufficient_observations','mixed',
                                    frozenset(),frozenset(),
                                    {'rule_validity_probability':explicit.probability})
        else:
            explicit=None
            if not observations:
                return HybridResult(world.copy(),None,'insufficient_observations','observed',
                                    frozenset(),frozenset(),{})

        if any(o.action.name!=action.name or len(o.action.args)!=len(action.args)
               for o in observations):
            return HybridResult(world.copy(),None,'incompatible_observations',mode,
                                frozenset(),frozenset(),
                                {'reason':'evidence action signature differs from request'})

        # Evidence selection and remote entity grounding are neural. The
        # empirical branch was constructed WITHOUT an alternative validity
        # predictor, avoiding conflicting legality decisions or mutable state.
        empirical_state,_,diag=self.empirical_model.predict_audited(
            observations,world,action)

        if diag['status']!='complete':
            return HybridResult(world.copy(),None,'empirical_'+diag['status'],mode,
                                frozenset(),frozenset(),{'empirical':diag,
                                'rule_validity_probability':explicit.probability if explicit else None})

        if mode=='observed':
            # Observation-derived changes are an estimate *if action occurs*,
            # not a justification for assuming action can occur right now.
            a,d=self._deltas(world,empirical_state)
            return HybridResult(world.copy(),None,'conditional_on_success','observed',
                                frozenset(),frozenset(),{'empirical':diag,
                                'conditional_additions':len(a),
                                'conditional_removals':len(d)},empirical_state)

        # Complete clauses of a partial rule bind any atom they explicitly
        # mention: newer observations may propose edits to OTHER facts only.
        mentioned=self._rule_effect_atoms(world,action)
        obs_add,obs_del=self._deltas(world,empirical_state)
        rule_add,rule_del=self._deltas(world,explicit.state)
        extra_add=obs_add-mentioned
        extra_del=obs_del-mentioned
        new_facts=(set(explicit.state.facts)|extra_add)-extra_del
        output=world.with_facts(new_facts)
        a,d=self._deltas(world,output)
        return HybridResult(output,True,'complete','mixed',a,d,
                            {'empirical':diag,
                             'rule_validity_probability':explicit.probability,
                             'extra_additions':len(extra_add),'extra_removals':len(extra_del),
                             'overlap_ignored':len((obs_add|obs_del)&mentioned),
                             'observed_policy':'declared_effect_atoms_take_precedence'})


@dataclass(frozen=True)
class StepRequest:
    action:Action
    observations:tuple[Observation,...]=()
    mode:Mode='complete'


@dataclass
class Rollout:
    final:World
    status:str
    steps:tuple[HybridResult,...]


def rollout(engine:HybridTransition,initial:World,
            requests:Sequence[StepRequest])->Rollout:
    """Fully autonomous: step n+1 sees step n's predicted state only."""
    state=initial.copy();trace=[]
    for req in requests:
        result=engine.predict(state,req.action,req.observations,req.mode)
        trace.append(result)
        if result.status not in ('complete','invalid_action'):
            return Rollout(state,result.status,tuple(trace))
        state=result.state
    return Rollout(state,'complete',tuple(trace))


def load(checkpoints='checkpoints',max_steps=10,
         threshold=.5,selector_variant='v28')->HybridTransition:
    root=Path(checkpoints)
    neural_rules=load_rules(str(root/'twm_v30_rules.pt'))
    empirical=load_empirical(checkpoints=str(root),max_steps=max_steps,
                            threshold=threshold,validity=False,
                            selector_variant=selector_variant)
    return HybridTransition(neural_rules,empirical)
