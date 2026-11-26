"""Autonomous multi-action loop with newly inferred effects (v2.7).
Every next step consumes this module's own previous neural prediction; no
oracle and no teacher forcing. Incomplete evidence halts safely by default.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
from twm.schema import World,Action,Rule
from .model import Observation


@dataclass(frozen=True)
class EvidenceRequest:
    observations: tuple[Observation,...]
    action: Action
    rule_update: Rule | None = None
    tag: str = ''


@dataclass(frozen=True)
class StateAudit:
    step: int
    state: World
    valid: bool | None
    status: str
    applied: int
    tag: str


@dataclass(frozen=True)
class MultiObsTrace:
    steps: tuple[StateAudit,...]
    final: World
    status: str


class MultiObsRollout:
    def __init__(self,predictor): self.predictor=predictor

    def run(self, initial: World, requests: Sequence[EvidenceRequest]):
        state=initial.copy();audits=[]
        for i,req in enumerate(requests):
            if req.rule_update is not None:
                if req.rule_update.action != req.action.name:
                    raise ValueError('rule update action mismatch')
                state=World(dict(state.entities),frozenset(state.facts),
                            {**state.rules,req.rule_update.action:req.rule_update})
            nxt,valid,diag=self.predictor.predict_audited(req.observations,state,req.action)
            state=nxt.copy()
            audits.append(StateAudit(i,state.copy(),valid,diag['status'],
                                     diag.get('applied',0),req.tag))
            if diag['status'] in ('partial_ambiguous','insufficient_controls'):
                return MultiObsTrace(tuple(audits),state.copy(),
                                     'stopped_'+diag['status'])
        return MultiObsTrace(tuple(audits),state.copy(),'complete')
