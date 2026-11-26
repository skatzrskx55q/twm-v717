"""TWM v2.6 autonomous *neural* multi-action rollout.

Only inputs: initial public world, demonstrations, actions, optional EXTERNAL
rule revisions. At no point may this module access generator truth, oracle,
precomputed paths, label maps, or a teacher-forced state.

A rule revision is an externally supplied change to the world's laws; it is
not an inference from observations and is reported explicitly.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Mapping, Sequence
from twm.schema import Action, Rule, World
from twm_v23.types import Demonstration


@dataclass(frozen=True)
class Request:
    demonstration: Demonstration
    action: Action
    rule_update: Rule | None = None
    tag: str = ''


@dataclass(frozen=True)
class StepAudit:
    index: int
    tag: str
    state: World
    valid: bool | None
    probability: float | None
    status: str
    applied_edits: int
    abstained_edits: int
    reasoning_steps: int
    rule_updated: bool
    caution: str = ''


@dataclass(frozen=True)
class Trace:
    initial: World
    steps: tuple[StepAudit, ...]
    final: World
    status: str


class AutonomousRollout:
    """Model-controlled closed-loop predictions; no semantic fallback.

    On ambiguity, the caller has an explicit choice:
    - `stop` (default): terminate, never claim a full subsequent prediction;
    - `continue`: propagate partial predicted state with a persistent warning.
    """
    def __init__(self, predictor):
        self.predictor=predictor

    def run(self, initial: World, requests: Sequence[Request],
            on_ambiguity: str='stop') -> Trace:
        if on_ambiguity not in ('stop','continue'):
            raise ValueError('on_ambiguity must be stop or continue')
        world=initial.copy()
        steps=[];uncertain=False;final_status='complete'
        for ix,request in enumerate(requests):
            updated=request.rule_update is not None
            if updated:
                if request.rule_update.action != request.action.name:
                    raise ValueError('rule_update must be for the requested action')
                world=World(dict(world.entities),frozenset(world.facts),
                            {**world.rules,request.rule_update.action:request.rule_update})
            next_world,valid,prob,audit=self.predictor.predict_audited(
                request.demonstration,world,request.action)
            # Defensive copying: predictor must never mutate the input.
            world=next_world.copy()
            status=audit['status'];final_status=status if status!='complete' else final_status
            if status=='partial_ambiguous':uncertain=True
            steps.append(StepAudit(
                index=ix,tag=request.tag,state=world.copy(),valid=valid,
                probability=prob,status=status,applied_edits=audit['applied_edits'],
                abstained_edits=len(audit['abstained_edits']),
                reasoning_steps=audit['reasoning_steps'],rule_updated=updated,
                caution='state is partial; further predictions are not verified' if uncertain else ''))
            if uncertain and on_ambiguity=='stop':
                final_status='partial_ambiguous_stopped'
                break
        if uncertain and on_ambiguity=='continue':final_status='partial_ambiguous_continued'
        elif not uncertain:final_status='complete'
        return Trace(initial.copy(),tuple(steps),world.copy(),final_status)
