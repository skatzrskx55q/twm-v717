"""Connect discovered hypotheses with v3.3's neural-driven active explorer.

External observations only. No access to hidden ground-truth rule or oracle.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
from .induce import Observation,rank_hypotheses,HypothesisRanker
from twm.schema import World
from twm_v33.active import ActiveWorldLearner,Hypothesis,Probe

@dataclass
class Discovery:
    status:str
    candidates:tuple[Hypothesis,...]
    scores:tuple[float,...]
    generated_count:int

class OpenWorldExplorer:
    def __init__(self,ranker:HypothesisRanker,transition_model):
        self.ranker=ranker
        self.transition_model=transition_model
        self.observations=[]
        self.last_discovery=None

    def add_observation(self,observed:Observation):
        # The caller must obtain before/after from an external environment.
        if self.observations:
            first=self.observations[0].action
            if observed.action.name!=first.name or len(observed.action.args)!=len(first.args):
                raise ValueError('A discovery session represents one action signature')
        self.observations.append(observed)

    def discover(self,top_k=5):
        result=rank_hypotheses(self.observations,self.ranker,top_k=top_k)
        hyps=tuple(Hypothesis(f'discovered_{i+1}',{rule.action:rule})
                   for i,(_,rule) in enumerate(result.ranked))
        found=Discovery(result.status,hyps,tuple(float(s) for s,_ in result.ranked),
                        result.generated_count)
        self.last_discovery=found
        return found

    def plan_next(self,world:World,probes:Sequence[Probe],budget=10.0):
        d=self.last_discovery or self.discover()
        if d.status!='candidate_hypotheses':
            return None,'insufficient_evidence'
        if len(d.candidates)<2:return None,'no_competing_hypotheses'
        # Start with equal priors: ranker output scores are not calibrated probabilities.
        agent=ActiveWorldLearner(self.transition_model,world,d.candidates,probes)
        proposal=agent.suggest(budget=budget)
        return (agent,proposal),proposal.status
