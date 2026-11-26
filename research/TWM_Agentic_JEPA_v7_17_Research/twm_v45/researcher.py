"""Information-only active researcher for the restricted binary-factor branch.

The researcher can REQUEST a measurement but cannot execute an experiment,
obtain its outcome, update a world, or access the benchmark truth generator.
The global meta-model stays frozen: adaptation is via updated support evidence.
"""
from __future__ import annotations
from itertools import product
import numpy as np
import torch
from .meta import ParityMetaLearner, EvidenceEpisode, validate


class Researcher:
    def __init__(self, model:ParityMetaLearner, evidence:EvidenceEpisode):
        x,y=validate(evidence.states,evidence.measured_outputs)
        if len({tuple(row) for row in x})!=len(x):
            raise ValueError('Duplicate conditions: measurements are assumed noise-free')
        self.model=model.eval()
        self.x=x.copy();self.y=y.copy();self.pending=None

    def suggest_experiment(self):
        if self.pending is not None: raise RuntimeError('Outstanding experiment must be measured first')
        n=self.x.shape[1]
        candidates=np.asarray(list(product((-1.,1.),repeat=n)),np.float32)
        measured={tuple(row) for row in self.x}
        unseen=np.asarray([z for z in candidates if tuple(z) not in measured],np.float32)
        if len(unseen)==0: return None
        with torch.no_grad():
            p,_,_=self.model.predict(torch.from_numpy(self.x),torch.from_numpy(self.y),torch.from_numpy(unseen))
            probs=p.cpu().numpy()
        # Max predictive entropy, approximate heuristic rather than exact EIG.
        chosen=unseen[int(np.argmin(np.abs(probs-.5)))].copy()
        self.pending=chosen
        return {'requested_conditions':chosen.tolist(), 'status':'external_measurement_required',
                'may_update_world':False}

    def observe_external(self,measured_conditions,measured_effect):
        if self.pending is None:raise RuntimeError('No pending experiment')
        q=np.asarray(measured_conditions,np.float32)
        if q.shape!=self.pending.shape or not np.array_equal(q,self.pending):
            raise ValueError('External measurement does not correspond to requested conditions')
        if measured_effect not in (-1,1):
            raise ValueError('Provide the actual external binary outcome; no simulated values')
        self.x=np.vstack((self.x,q[None,:]));self.y=np.append(self.y,np.float32(measured_effect))
        self.pending=None
        return {'measured_count':len(self.y),'status':'measured_evidence_appended',
                'world_state_changed':False}

    def provisional(self,q):
        return self.model.propose(EvidenceEpisode(self.x,self.y),q)
