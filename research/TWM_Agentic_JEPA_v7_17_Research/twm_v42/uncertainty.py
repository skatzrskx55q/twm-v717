"""Learned reliability estimation and split-conformal *set prediction*.

This module never imports a world simulator, a synthetic law, the correct future
state, or a symbolic law interpreter. It only sees observations and v4.1 neural
predictions. The ground truth is used to train/calibrate and evaluate, not to
infer. The conformal coverage statement requires exchangeable calibration/test
samples and does NOT automatically hold across novel law families.

At inference, all outputs are provisional. The model never changes World.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn

FEATURE_DIM = 11


def predictor_features(X, y, mask, q, n, logits, variance):
    """Compute *label-free* diagnostics; shapes match twm_v41 predictor forward.

    X [B,K,8], y and mask [B,K], query [B,8], n [B], logits/variance [B].
    No real future, law ID, semantic rule execution, or ground-truth target.
    """
    if X.ndim != 3 or q.shape != (X.shape[0],8) or y.shape != mask.shape != X.shape[:2]:
        raise ValueError('Bad episode tensors')
    B, K, _ = X.shape
    if n.shape != (B,) or logits.shape != (B,) or variance.shape != (B,):
        raise ValueError('Bad diagnostic tensors')
    active = torch.arange(8,device=X.device)[None,:] < n[:,None]
    # Hamming distances, normalized by variable number of factors.
    mismatch = ((X != q[:,None,:]) & active[:,None,:]).float().sum(-1) / n.float()[:,None]
    plus = (mask > .5) & (y > 0)
    minus = (mask > .5) & (y < 0)
    large = torch.full_like(mismatch,2.)
    dplus = torch.where(plus, mismatch, large).min(-1).values
    dminus = torch.where(minus,mismatch, large).min(-1).values
    dplus = torch.where(dplus > 1, torch.ones_like(dplus), dplus)
    dminus = torch.where(dminus > 1, torch.ones_like(dminus), dminus)
    d_any = torch.where(mask>.5,mismatch,large).min(-1).values.clamp(max=1)
    n_obs=mask.sum(-1).clamp(min=1)
    positive=(plus.float().sum(-1)/n_obs)
    prediction=(logits>=0)
    agreed = torch.where(prediction[:,None], plus, minus) & (mismatch == d_any[:,None])
    all_ties = ((mismatch == d_any[:,None]) & (mask>.5)).float().sum(-1).clamp(min=1)
    local_agreement=agreed.float().sum(-1)/all_ties
    logit_abs=logits.abs().clamp(max=20)
    return torch.stack((
        logit_abs/10, torch.sigmoid(logit_abs), torch.log1p(variance.clamp(min=0))/5,
        d_any,dplus,dminus,(dplus-dminus),
        n_obs/40, n.float()/8, positive, local_agreement
    ),-1)


class ReliabilityHead(nn.Module):
    """Trainable probability that the *current neural prediction* is correct.

    Never flips the predicted class. In particular, a model lacking a new law
    will not automatically infer it from a high reliability score.
    """
    def __init__(self,hidden=24):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(FEATURE_DIM,hidden),nn.SiLU(),
                               nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,1))
    def forward(self, diagnostics):
        if diagnostics.shape[-1]!=FEATURE_DIM:raise ValueError('Expected 11 diagnostics')
        return self.net(diagnostics).squeeze(-1)


@dataclass(frozen=True)
class SplitConformal:
    """Fixed threshold learned only from an independent calibration split."""
    qhat: float
    alpha: float
    n_cal: int
    source: str = 'exchangeable_ID_validation_only'

    @staticmethod
    def fit(prob_class1, true_class, alpha=.1, source='exchangeable_ID_validation_only'):
        p=torch.as_tensor(prob_class1,dtype=torch.float64).flatten()
        target=torch.as_tensor(true_class,dtype=torch.int64).flatten()
        if len(p)!=len(target) or len(p)<20:raise ValueError('At least 20 calibration cases')
        if not (0 < alpha < 1) or bool(((p<0)|(p>1)).any()):raise ValueError('Bad probabilities/alpha')
        scores=torch.where(target==1,1-p,p)
        rank=math.ceil((len(scores)+1)*(1-alpha))
        # q=1 gives valid full prediction sets when sample is too small.
        q=1.0 if rank>len(scores) else float(torch.sort(scores).values[rank-1])
        return SplitConformal(q,alpha,len(scores),source)

    def classes(self, p1):
        if not 0<=p1<=1:raise ValueError('Not a probability')
        # Nonconformity of y=0 is p1 and of y=1 is 1-p1.
        return tuple(label for label,score in ((0,p1),(1,1-p1)) if score<=self.qhat+1e-12)


def reliable_probability(logits, reliability_logit):
    """Map probability of correctness to probability of class 1 (no class flip).

    The clipping at .5 means this head cannot quietly substitute another
    action/prediction for the base neural world model.
    """
    correctness=reliability_logit.sigmoid().clamp(min=.5,max=1.-1e-6)
    return torch.where(logits>=0,correctness,1-correctness)


def assess(base_model, reliability_head, conformal, X,y,mask,q,n):
    """Runtime prediction on support + query only, NEVER the true outcome.

    Always abstains from changing the world; provisional forecasts must be
    tested in a real/simulated experiment before being committed.
    """
    base_model.eval();reliability_head.eval()
    with torch.no_grad():
        logits,variance,_=base_model(X,y,mask,q,n)
        risk_logit=reliability_head(predictor_features(X,y,mask,q,n,logits,variance))
        pc=reliable_probability(logits,risk_logit)
    results=[]
    for i in range(len(pc)):
        p=float(pc[i]);classes=conformal.classes(p)
        results.append({'effect_probability':p, 'prediction_set':classes,
                        'status':'provisional_singleton' if len(classes)==1 else 'insufficient_evidence',
                        'suggested_label':classes[0] if len(classes)==1 else None,
                        'may_update_world':False,
                        'reliability_estimate':float(risk_logit[i].sigmoid()),
                        'original_probability':float(logits[i].sigmoid()),
                        'exchangeability_required':True})
    return results


@torch.no_grad()
def self_consistency_score(base_model, X, y, mask, n):
    """Out-of-sample reconstruction error of *already observed* transitions.

    Every context is predicted from all OTHER contexts of that same world. No
    hidden law, unobserved future label or oracle is used. If this is large,
    the base world model cannot explain the world even retrospectively.
    This is a diagnostic, not a logical proof of a novel law.
    """
    B,K,_=X.shape
    if y.shape != mask.shape != (B,K):raise ValueError('Bad observations')
    total=torch.zeros(B,device=X.device)
    count=torch.zeros(B,device=X.device)
    for k in range(K):
        if not bool((mask[:,k]>.5).any()):continue
        other=mask.clone()
        other[:,k]=0
        if bool(((other.sum(-1)<2)&(mask[:,k]>.5)).any()):
            raise ValueError('At least two other observations required for leave-one-out')
        # No query label given to the neural predictor: only withheld X[:,k].
        logits,_,_=base_model(X,y,other,X[:,k,:],n)
        truth=(y[:,k]+1)/2
        error=torch.nn.functional.binary_cross_entropy_with_logits(logits,truth,reduction='none')
        valid=mask[:,k]>.5
        total += error*valid
        count += valid
    return total/count.clamp(min=1)


@dataclass(frozen=True)
class ExperienceGuard:
    threshold: float
    calibration_size: int
    reject_quantile: float
    kind: str='ID_leave_one_out_consistency'

    @classmethod
    def fit(cls,scores, reject_quantile=.95):
        scores=torch.as_tensor(scores,dtype=torch.float64).flatten()
        if len(scores)<100: raise ValueError('Use >=100 independent calibration worlds')
        if not 0<reject_quantile<1:raise ValueError('Invalid quantile')
        k=int(math.ceil((len(scores)+1)*reject_quantile))
        t=float(scores.sort().values[min(len(scores),k)-1])
        return cls(t,len(scores),reject_quantile)

    def accepts(self,score):return score<=self.threshold


def assess_with_guard(base_model,head,conformal,guard,X,y,mask,q,n):
    """Refuse provisional prediction when known experiences contradict model.

    The base model is evaluated by leave-one-out on OBSERVED experiences only.
    The guard itself never returns a counterfactual or correct next state.
    """
    proposed=assess(base_model,head,conformal,X,y,mask,q,n)
    consistency=self_consistency_score(base_model,X,y,mask,n)
    for idx,rec in enumerate(proposed):
        rec['observed_experience_loss']=float(consistency[idx])
        rec['experience_consistent']=bool(guard.accepts(float(consistency[idx])))
        if not rec['experience_consistent']:
            rec['prediction_set']=(0,1)
            rec['suggested_label']=None
            rec['status']='model_mismatch_recheck_world'
        rec['may_update_world']=False
    return proposed
