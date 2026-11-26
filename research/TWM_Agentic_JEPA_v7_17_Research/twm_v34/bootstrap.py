"""Bridge structural rule induction to v3.3 active experiments.

NO simulator calls. Candidate laws are inferred from witnessed transitions,
then checked via v3.0 neural world predictions and v3.3 experiment chooser.
The user/external environment MUST supply actual probe outcome to observe().
"""
from __future__ import annotations
from dataclasses import dataclass
from twm.schema import World
from twm_v33.active import ActiveWorldLearner,Hypothesis,Probe,Proposal
from .induce import rank_hypotheses,HypothesisRanker,Observation

@dataclass
class Exploration:
    result:object
    learner:ActiveWorldLearner|None
    proposal:Proposal|None
    status:str


def suggest_validation(observations, world:World, probes:list[Probe],
                       ranker:HypothesisRanker,predictor, top_k=8, budget=4.0):
    if any(o.before.rules or o.after.rules for o in observations):
        raise ValueError('Inference observations must NOT contain hidden ground-truth rules')
    result=rank_hypotheses(observations,model=ranker,top_k=top_k)
    if len(result.ranked)<2:
        return Exploration(result,None,None,'insufficient_competing_hypotheses')
    hypotheses=[Hypothesis(f'inferred_{i}',{r.action:r})
                for i,(_,r) in enumerate(result.ranked)]
    # Prior is intentionally UNIFORM: ranker scores are not calibrated beliefs.
    learner=ActiveWorldLearner(predictor,world,hypotheses,probes)
    p=learner.suggest(budget=budget)
    return Exploration(result,learner,p,p.status)
