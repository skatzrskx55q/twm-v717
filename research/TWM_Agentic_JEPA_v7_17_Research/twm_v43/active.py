"""TWM v4.3: active falsification of frozen neural world-model predictions.

Prediction-time inputs: measured (condition_vector, outcome) experiences and
unmeasured candidate conditions. The true law/oracle is NEVER imported.

A frozen learned v4.1 predictor supplies forecasts. Episodic kernel ridge
hypotheses are fitted from the current world's measured experiences; the
planner chooses counterfactual probes where those hypotheses DISAGREE with
the learned predictor. A probe is not itself a simulated world transition.

The kernel bank / probe scoring is algorithmic, not a trained neural planner.
Only externally supplied outcomes are considered observations. No mutation
of World is permitted from a provisional forecast.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from itertools import product
from typing import Optional
import numpy as np
import torch


# Episodic regressors: inductive biases, never encoded world-specific laws.
_KERNELS=(('poly',2,.07),('poly',4,.07),('rbf',.65,.12),('rbf',1.5,.08))


def _kernel(a,b,kind,param,n):
    """PSD kernels on bipolar condition vectors [N,n] and [M,n]."""
    product_matrix=np.asarray(a,dtype=float) @ np.asarray(b,dtype=float).T
    if kind=='poly': return ((1+product_matrix/n)/2)**param
    if kind=='rbf': return np.exp(-param * (n-product_matrix)/2)
    raise ValueError('Unknown kernel')


def enumerate_unseen(support, n):
    if not (2<=n<=8):raise ValueError('2..8 factors supported')
    seen={tuple(int(v) for v in row) for row in support}
    return np.array([row for row in product((-1,1),repeat=n) if row not in seen],dtype=np.float32).reshape(-1,n)


class EpisodicHypotheses:
    """Fit competing numerical response surfaces to OBSERVED examples only.

    Each fit is a regularized kernel model, and its validation quality comes
    from leave-one-out predictions. No known law labels or future results.
    """
    def __init__(self, x,y):
        self.x=np.asarray(x,dtype=np.float64)
        self.y=np.asarray(y,dtype=np.float64)
        if self.x.ndim!=2 or self.y.shape!=(len(self.x),):raise ValueError('Bad histories')
        self.n=self.x.shape[1]
        if len(self.x)<3 or self.n<2 or self.n>8:raise ValueError('Need >=3 experiences and 2..8 factors')
        if not np.isin(self.x,(-1,1)).all() or not np.isin(self.y,(-1,1)).all():
            raise ValueError('Inputs must be bipolar')
        if len(set(map(tuple,self.x)))!=len(self.x):raise ValueError('Duplicate outcomes for one condition; use a noise-aware model')
        self.models=[]
        for kind,param,ridge in _KERNELS:
            k=_kernel(self.x,self.x,kind,param,self.n)
            a=k+ridge*np.eye(len(self.x))
            inv=np.linalg.inv(a)
            alpha=inv@self.y
            # Each example is predicted using the *other* measured examples.
            loo=self.y-alpha/np.diag(inv)
            loss=np.mean((np.clip(loo,-1,1)-self.y)**2)
            self.models.append((kind,param,alpha,loss))
        losses=np.array([entry[-1] for entry in self.models])
        # Relative weights are data-driven, not a hand-coded law selector.
        w=np.exp(-4*(losses-np.min(losses)))
        self.weights=w/w.sum()
        self.validation_losses=losses.tolist()

    def predict(self,candidates):
        q=np.asarray(candidates,dtype=np.float64)
        if q.ndim!=2 or q.shape[1]!=self.n:raise ValueError('Bad candidate shape')
        individual=[]
        for kind,param,alpha,_ in self.models:
            p=_kernel(q,self.x,kind,param,self.n)@alpha
            individual.append((np.clip(p,-1,1)+1)/2)
        preds=np.array(individual)
        return (self.weights[:,None]*preds).sum(axis=0),preds


@torch.no_grad()
def neural_probabilities(model,x,y,candidates):
    """Batched forecasts from the frozen learned v4.1 model, no future truth."""
    x=np.asarray(x,dtype=np.float32); y=np.asarray(y,dtype=np.float32)
    q=np.asarray(candidates,dtype=np.float32)
    n=x.shape[1]; count=len(q)
    if count==0:return np.zeros((0,),dtype=float)
    if q.ndim!=2 or q.shape[1]!=n or n>8:raise ValueError('Bad candidates')
    out=[]
    model.eval()
    for start in range(0,count,64):
        part=q[start:start+64];b=len(part);k=len(x)
        X=torch.zeros((b,k,8),dtype=torch.float32)
        Q=torch.zeros((b,8),dtype=torch.float32)
        X[:,:,:n]=torch.from_numpy(x)[None,:,:].expand(b,-1,-1)
        Q[:,:n]=torch.from_numpy(part)
        yy=torch.from_numpy(y)[None,:].expand(b,-1)
        logits,_,_=model(X, yy,torch.ones_like(yy),Q,torch.full((b,),n,dtype=torch.long))
        out.extend(logits.sigmoid().tolist())
    return np.array(out,dtype=np.float64)


@dataclass
class Probe:
    conditions: tuple[int,...]
    neural_probability: float
    alternative_probability: float
    disagreement: float
    selection_score: float
    status: str='experiment_requested'
    may_update_world: bool=False


class ActiveFalsifier:
    """Sequential probing only. Cannot execute probes by itself."""
    def __init__(self,model, observed_x, observed_y, seed=0, allowed_probes=None):
        self.model=model
        self.x=np.asarray(observed_x,dtype=np.float32).copy()
        self.y=np.asarray(observed_y,dtype=np.float32).copy()
        if self.x.ndim!=2 or self.y.shape!=(len(self.x),):raise ValueError('Invalid observations')
        if len(self.x)<3 or not 2<=self.x.shape[1]<=8:raise ValueError('Need >=3 observed rows and 2..8 conditions')
        if not np.isin(self.x,(-1,1)).all() or not np.isin(self.y,(-1,1)).all():raise ValueError('Bipolar data only')
        self.rng=np.random.default_rng(seed)
        self.allowed_probes=None if allowed_probes is None else {tuple(int(v) for v in row) for row in allowed_probes}
        self.history=[]
        self._proposed:Optional[Probe]=None

    def choose(self,strategy='active'):
        if self._proposed is not None:raise RuntimeError('Probe outstanding: record its actual outcome first')
        candidates=enumerate_unseen(self.x,self.x.shape[1])
        if self.allowed_probes is not None:
            candidates=np.asarray([row for row in candidates if tuple(int(v) for v in row) in self.allowed_probes],dtype=np.float32).reshape(-1,self.x.shape[1])
        if len(candidates)==0:return None
        alt=EpisodicHypotheses(self.x,self.y)
        p_alt,ensemble=alt.predict(candidates)
        p_nn=neural_probabilities(self.model,self.x,self.y,candidates)
        distances=(candidates[:,None,:]!=self.x[None,:,:]).sum(-1)
        coverage=np.exp(-np.min(distances,axis=1)/max(1,self.x.shape[1]))
        disagreement=np.abs(p_alt-p_nn)
        # Diagnostic score; does not assert existence of a causal law.
        # Also probes where the NUMERICAL alternatives disagree internally.
        spread=np.std(ensemble,axis=0)
        scores=(disagreement * (.5+.5*np.abs(p_nn-.5)*2)*(.7+.3*coverage)
                + .2*spread + .03*coverage)
        if strategy=='active': index=int(np.argmax(scores))
        elif strategy=='random':index=int(self.rng.integers(len(candidates)))
        elif strategy=='uncertainty':index=int(np.argmin(np.abs(p_nn-.5)))
        else:raise ValueError('Unknown strategy')
        probe=Probe(tuple(int(v) for v in candidates[index]),float(p_nn[index]),
                    float(p_alt[index]),float(disagreement[index]),float(scores[index]))
        self._proposed=probe
        return probe

    def observe(self,probe,measured_outcome):
        if probe is not self._proposed:raise ValueError('Only the outstanding probe can be recorded')
        if measured_outcome not in (-1,1):raise ValueError('Outcome must be -1 or +1')
        result=int(measured_outcome)
        self.history.append({'conditions':probe.conditions,'measured_outcome':result,
            'predicted_label':1 if probe.neural_probability>=.5 else -1,
            'model_falsified':bool((probe.neural_probability>=.5)!=(result==1)),
            'neural_probability_before_measurement':probe.neural_probability,
            'status':'measured_counterexample' if ((probe.neural_probability>=.5)!=(result==1)) else 'measured_consistent'})
        self.x=np.concatenate((self.x,np.asarray(probe.conditions,dtype=np.float32)[None,:]),axis=0)
        self.y=np.concatenate((self.y,np.array([result],dtype=np.float32)))
        self._proposed=None
        return dict(self.history[-1])

    def provisional(self,conditions):
        """A future proposal, NOT a world-state update or a discovered rule.

        After a measured counterexample, this frozen base model is considered
        unfit for unverified predictions in the current world until repaired.
        """
        q=np.asarray(conditions,dtype=np.float32)
        if q.shape!=(self.x.shape[1],) or not np.isin(q,(-1,1)).all():
            raise ValueError('Query must be one bipolar condition vector')
        known=np.flatnonzero(np.all(self.x==q,axis=1))
        if len(known):
            return {'status':'measured_event','measured_outcome':int(self.y[known[-1]]),
                    'suggested_label':None,'may_update_world':False}
        p=float(neural_probabilities(self.model,self.x,self.y,q[None,:])[0])
        refuted=any(item['model_falsified'] for item in self.history)
        return {'status':'model_falsified_abstain' if refuted else 'unverified_proposal',
                'neural_probability':p,
                'suggested_label':None if refuted else int(1 if p>=.5 else -1),
                'may_update_world':False,'counterexamples_observed':int(refuted)}

    def state(self):
        return {'observations':len(self.y),'probes_measured':len(self.history),
                'counterexamples_found':sum(int(row['model_falsified']) for row in self.history),
                'may_update_world':False,
                'status':'hypothesis_challenged' if any(row['model_falsified'] for row in self.history) else 'evidence_insufficient_or_consistent'}
