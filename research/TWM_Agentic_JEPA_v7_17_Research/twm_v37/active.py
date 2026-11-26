"""External-intervention requests based on learned beliefs; no world oracle."""
from __future__ import annotations
from dataclasses import dataclass
from .model import infer,select_probe,decisions,MODES
from twm_v34.induce import Observation

@dataclass(frozen=True)
class ExperimentRequest:
    perform_action:bool
    context_enabled:bool
    description:str
    requires_external_result:bool=True

class ActiveContrastSession:
    def __init__(self,model,context_predicate,observations=(),min_confidence=.7,
                 available_modes=MODES):
        self.model=model
        self.context_predicate=context_predicate
        self.observations=list(observations)
        self.min_confidence=min_confidence
        self.available_modes=tuple(available_modes)
        if not set(self.available_modes).issubset(MODES):
            raise ValueError("Invalid available experiments")
        self.requests=[]

    def update(self,measured_observation:Observation):
        if not isinstance(measured_observation,Observation):
            raise TypeError('Only externally measured observations accepted')
        if self.observations and (measured_observation.action.name!=self.observations[0].action.name or
                 len(measured_observation.action.args)!=len(self.observations[0].action.args)):
            raise ValueError('Different action signatures cannot share a session')
        self.observations.append(measured_observation)

    def beliefs(self):
        return infer(self.observations,self.context_predicate,self.model)

    def status(self):
        ev,post=self.beliefs()
        return decisions(ev,post,self.min_confidence)

    def next_request(self):
        ev,post=self.beliefs()
        mode,scores=select_probe(post,allowed=self.available_modes)
        if mode is None:return None
        if max(scores.values())<1e-4:return None
        req=ExperimentRequest(mode[0],mode[1],
            'Prepare comparable initial world, set observable context to '+str(mode[1])+
            ', perform action='+str(mode[0])+', measure before/after; no result may be invented.')
        self.requests.append(req)
        return req
