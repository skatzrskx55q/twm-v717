"""An active *request* policy. Real experiment data must be supplied externally."""
from __future__ import annotations
from dataclasses import dataclass
from .model import MODES,neural_infer,propose_probe,classifications

@dataclass
class ExperimentRequest:
    action_attempted:bool
    context1:bool
    context2:bool
    expected_information_bits:float

class ActiveSession:
    def __init__(self,model,context_predicates,observations):
        self.model=model
        self.context_predicates=tuple(context_predicates)
        self.observations=list(observations)
        self.requested=[]

    def ask(self,allowed=MODES):
        ev,ps=neural_infer(self.observations,self.context_predicates,self.model)
        observed_modes=set()
        # Already used modes are de-prioritized; if all available have been
        # used, requests can repeat to reduce measurement noise.
        from .model import _context_presence
        for obs in self.observations:
            observed_modes.add((bool(obs.attempted),*(_context_presence(obs,p) for p in self.context_predicates)))
        untried=tuple(m for m in allowed if m not in observed_modes)
        mode,scores=propose_probe(ps,allowed=untried if untried else allowed)
        if mode is None:return None
        request=ExperimentRequest(*mode,float(scores[mode]))
        self.requested.append(request)
        return request

    def observe(self,measured_observation):
        """Caller provides a measured result; no oracle/simulator imported."""
        from twm_v34.induce import _validate
        _validate(self.observations+[measured_observation])
        self.observations.append(measured_observation)

    def current(self):
        ev,ps=neural_infer(self.observations,self.context_predicates,self.model)
        return dict(zip(ev.templates,classifications(ps))),ps
