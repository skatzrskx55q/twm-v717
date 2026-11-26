"""Observation-only iterative hypothesis refinement; never executes a world.

A real operator or external test harness must execute each proposal and supply
an Observation containing an actual measured outcome. The API never calls the
reference simulator and does not infer ground-truth outcomes by fiat.
"""
from dataclasses import dataclass
from twm_v34.induce import Observation
from .model import induce

@dataclass(frozen=True)
class VerificationRequest:
    reason: str
    before: object
    action: object
    requires_external_outcome: bool = True

class OnlineEvidenceSession:
    def __init__(self,effect_model,guard_model,observations=(),
                 min_successful_attempts=12,threshold=.5,guard_threshold=.5):
        self.effect_model=effect_model
        self.guard_model=guard_model
        self.observations=[]
        self.min_successful_attempts=min_successful_attempts
        self.threshold=threshold;self.guard_threshold=guard_threshold
        for obs in observations:self.observe(obs)

    def observe(self, observation:Observation):
        if not isinstance(observation,Observation):
            raise TypeError('Use externally measured Observation(before, action, after, outcome)')
        if self.observations:
            current=self.observations[0].action
            if observation.action.name!=current.name or len(observation.action.args)!=len(current.args):
                raise ValueError('Single session is limited to one action signature')
        self.observations.append(observation)
        return len(self.observations)

    def hypothesis(self):
        return induce(self.observations,self.effect_model,self.guard_model,
                      self.threshold,guard_threshold=self.guard_threshold)

    def next_request(self):
        """Offer repeated intervention to challenge co-occurring effects.

        Realistic use requires resetting/preparing a comparable starting world.
        This cannot resolve *perfect* structural confounding by itself.
        """
        if len([o for o in self.observations if o.attempted and o.succeeded])>=self.min_successful_attempts:
            return None
        anchor=next((o for o in self.observations if o.attempted and o.succeeded),None)
        if anchor is None:return None
        return VerificationRequest('Repeat a controlled action with a comparable initial state; compare observed deltas.',
                                   anchor.before.copy(),anchor.action)
