"""Observe real results, update per-world neural coefficients, never assert truth.

The external world/experiment runner is responsible for measurement; this
controller never calls a synthetic rule or mutates a world state itself.
"""
from __future__ import annotations
from .repair import EpisodicNeuralRepair, FitConfig
from twm_v43.active import ActiveFalsifier


class AdaptiveResearcher:
    def __init__(self, frozen_model, x, y, *, seed=0, allowed_probes=None, fit_config=None):
        self.planner=ActiveFalsifier(frozen_model,x,y,seed=seed,allowed_probes=allowed_probes)
        self.adapter=EpisodicNeuralRepair(x,y,config=fit_config or FitConfig())
        self.last_update=None

    def choose(self, strategy='active'):
        return self.planner.choose(strategy)

    def observe(self,probe, measured_outcome):
        # The planner enforces that this was an outstanding, externally measured
        # probe. Only then do we update the learned local world response head.
        info=self.planner.observe(probe,measured_outcome)
        update=self.adapter.observe(probe.conditions,measured_outcome)
        self.last_update=update
        return {'measurement':info,'neural_update':update,'may_update_world':False}

    def provisional(self, query):
        import numpy as np
        x=np.asarray(query,dtype=np.float32)
        if x.shape!=(self.planner.x.shape[1],):raise ValueError('Bad query')
        measured=np.flatnonzero(np.all(self.planner.x==x,axis=1))
        if len(measured):
            return {'status':'measured_event','outcome':int(self.planner.y[measured[-1]]),
                    'may_update_world':False}
        p=float(self.adapter.propose(x).probabilities[0])
        return {'status':'provisional_repaired_hypothesis',
                'probability':p,'predicted_label':1 if p>=0.5 else -1,
                'neural_fit_events':self.adapter.fit_events,
                'measurements':len(self.planner.y),'may_update_world':False,
                'requires_independent_validation':True}
