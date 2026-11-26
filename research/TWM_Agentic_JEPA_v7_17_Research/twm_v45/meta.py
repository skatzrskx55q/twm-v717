"""Evidence-conditioned META classifier for a deliberately LIMITED law family.

The candidate parity functions are enumerated by infrastructure. A shared learned
PyTorch MLP scores *how well candidates explain measurements*. The learned score
is trained across worlds and is reused on an unseen world's observed examples.
No true rules, oracle or simulator are imported at inference. This is a hybrid
neural/symbolic baseline for meta-adaptation, NOT a universal world model.

All predictions are provisional. The caller must obtain measurements from an
external environment, never from this module. Unknown law families cannot be
ruled out merely because one parity candidate fits a small support set.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn


def validate(x, y, q=None):
    x=np.asarray(x,dtype=np.float32)
    y=np.asarray(y,dtype=np.float32)
    if x.ndim != 2 or not (2 <= x.shape[1] <= 10) or len(x) < 3:
        raise ValueError('3+ observations, 2..10 bipolar factors required')
    if y.shape!=(len(x),) or not np.isin(x,(-1,1)).all() or not np.isin(y,(-1,1)).all():
        raise ValueError('Only measured bipolar states/outputs are accepted')
    if q is not None:
        q=np.asarray(q,dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != x.shape[1] or not np.isin(q,(-1,1)).all():
            raise ValueError('Query shape or values incompatible with measured evidence')
    return x,y


def parity_features(states:torch.Tensor, masks:torch.Tensor) -> torch.Tensor:
    """Parity basis for every mask: a typed FEATURE EXPANDER, not a law oracle."""
    if states.ndim != 2:
        raise ValueError('states must be [samples, factors]')
    n=states.shape[-1]
    selections=((masks[:,None] >> torch.arange(n,device=states.device)) & 1).float()
    negative=(states<0).float()
    overlaps=negative @ selections.T
    return 1.-2.*torch.remainder(overlaps,2.)


@dataclass(frozen=True)
class EvidenceEpisode:
    states: np.ndarray
    measured_outputs: np.ndarray


@dataclass(frozen=True)
class Prediction:
    status:str
    probability:float
    support_fit:float
    model_confidence:float
    measured_count:int
    may_update_world:bool=False


class ParityMetaLearner(nn.Module):
    """Shared MLP scores signed parity hypotheses from within-world evidence.

    Network input per hypothesis: fraction of examples correctly explained,
    fraction of factors in the candidate, support/sample density, and
    evidence margin. Candidate generation is explicit, trainable weights only
    decide their posterior mass; hence compare against symbolic search.
    """
    def __init__(self, hidden:int=32):
        super().__init__()
        self.scorer=nn.Sequential(nn.Linear(4,hidden),nn.GELU(),nn.Linear(hidden,hidden),
                                  nn.GELU(),nn.Linear(hidden,1))

    @staticmethod
    def _candidates(x:torch.Tensor,y:torch.Tensor):
        n=x.shape[1]
        mask=torch.arange(1<<n,device=x.device,dtype=torch.long)
        basis=parity_features(x,mask)
        corr=(y[:,None]*basis).mean(0)
        # Both positive and negative signed parity are possible.
        signed=torch.cat((corr,-corr),dim=0)
        k=((mask[:,None] >> torch.arange(n,device=x.device)) & 1).sum(1)
        degree=torch.cat((k,k)).float()/n
        density=torch.full_like(signed,min(len(x)/(2**n),1.))
        feat=torch.stack(((signed+1.)/2.,degree,density,signed.abs()),dim=-1)
        return mask,feat,signed,basis

    def hypothesis_scores(self,x:torch.Tensor,y:torch.Tensor):
        mask, feat, signed, basis=self._candidates(x,y)
        return self.scorer(feat).flatten(),mask,signed

    def predict(self,x:torch.Tensor,y:torch.Tensor,q:torch.Tensor):
        scores,masks,correlations=self.hypothesis_scores(x,y)
        weights=torch.softmax(scores,dim=0)
        phi=parity_features(q,masks)
        signed_phi=torch.cat((phi,-phi),dim=1)
        # Mixture probability for noiseless +/- laws. (Clamped solely for log loss.)
        prob=((signed_phi+1.)/2.)@weights
        return prob.clamp(1e-6,1-1e-6),weights,correlations

    @torch.no_grad()
    def propose(self, evidence:EvidenceEpisode, query,
                min_support_fit:float=.90, min_predictive_confidence:float=.70):
        x,y=validate(evidence.states,evidence.measured_outputs)
        q=np.asarray(query,dtype=np.float32).reshape(1,-1)
        validate(x,y,q)
        self.eval()
        xp,yp,qp=map(torch.from_numpy,(x,y,q))
        probs,weights,correlations=self.predict(xp,yp,qp)
        p=float(probs[0])
        support_fit=float((1+torch.max(correlations))/2.)
        confidence=float(max(p,1-p))
        max_posterior=float(weights.max())
        if support_fit < min_support_fit:
            state='possible_out_of_family_law'
        elif confidence < min_predictive_confidence:
            state='insufficient_evidence'
        else:
            state='provisional_hypothesis'
        return Prediction(state,p,support_fit,confidence,len(x),False)

    def save(self,path):
        # Torch state_dict is intended for local trusted files; no oracles saved.
        torch.save({'state_dict':self.state_dict(),'hidden':self.scorer[0].out_features},path)

    @classmethod
    def load(cls,path):
        obj=torch.load(path,map_location='cpu',weights_only=True)
        model=cls(obj['hidden']);model.load_state_dict(obj['state_dict']);model.eval()
        return model
