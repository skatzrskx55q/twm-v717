"""TWM v4.4 episodic neural correction using observations only.

This module accepts binary factor states and measured effects, not truth rules.
A learnable neural response surface is adapted by gradient descent *for this world*.
The basis (Walsh/interaction features of orders 0..4) encodes a limited bias;
it is NOT a semantic interpreter for arbitrary world relations. Neither an oracle
nor a world state transition is available to this module. Outputs are provisional.

Important: model features only support up to 8 BINARY factors; training follows
measurements. Neural fit is *not* evidence of successful generalization without
an independent holdout and comparisons to a fixed numerical baseline.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
from typing import Optional
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class FitConfig:
    steps: int=120
    lr: float=0.12
    l1: float=0.025
    l2: float=0.004
    order: int=4


def _validate(x, y, q=None):
    x=np.asarray(x,dtype=np.float32); y=np.asarray(y,dtype=np.float32)
    if x.ndim!=2 or y.shape!=(x.shape[0],) or not (2<=x.shape[1]<=8) or len(x)<3:
        raise ValueError('Expect >=3 observations over 2..8 binary factors')
    if not np.isin(x,(-1,1)).all() or not np.isin(y,(-1,1)).all():
        raise ValueError('Bipolar measured data only')
    if len({tuple(row) for row in x})!=len(x):
        raise ValueError('Duplicate conditions: noisy repeated data need another estimator')
    if q is not None:
        q=np.asarray(q,dtype=np.float32)
        if q.ndim!=2 or q.shape[1]!=x.shape[1] or not np.isin(q,(-1,1)).all():
            raise ValueError('Query mismatch')
    return x,y


class PolynomialNeuralHead(nn.Module):
    """World-local learned logistic head over interaction features."""
    def __init__(self,n:int,max_order=4):
        super().__init__()
        if not 2<=n<=8:raise ValueError('2..8 factors')
        self.n=n
        self.terms=[t for degree in range(1,min(max_order,n)+1)
                    for t in combinations(range(n),degree)]
        index_rows=[list(t)+[n]*(4-len(t)) for t in self.terms]
        self.register_buffer('term_indices',torch.tensor(index_rows,dtype=torch.long))
        self.weight=nn.Parameter(torch.zeros(len(self.terms)))
        self.bias=nn.Parameter(torch.tensor(0.))
        self.register_buffer('penalty',torch.tensor([1+0.15*(len(t)-1) for t in self.terms]))

    def phi(self, x):
        if x.ndim!=2 or x.shape[1]!=self.n:raise ValueError('Bad factor shape')
        padded=torch.cat((x,torch.ones((x.shape[0],1),dtype=x.dtype,device=x.device)),dim=1)
        return padded[:,self.term_indices].prod(dim=-1)

    def forward(self,x):
        return self.phi(x)@self.weight+self.bias


@dataclass
class RepairResult:
    status: str
    probabilities: np.ndarray
    measured_count: int
    heldout_validation_accuracy: Optional[float]
    may_update_world: bool=False


class EpisodicNeuralRepair:
    """Re-fits local neural weights on externally measured examples only.

    Training and all predictions are local to one world's evidence. A fixed
    base neural predictor can be used by the caller as an independent control,
    but the repair module neither imports it nor reads the true law.
    """
    def __init__(self,x,y,config:FitConfig|None=None):
        self.config=config or FitConfig()
        self.x,self.y=_validate(x,y)
        self.model:Optional[PolynomialNeuralHead]=None
        self.fit_events=0
        self.last_training_loss=None
        self.fit()

    def fit(self):
        """Optimize real neural weights by accelerated proximal gradient descent.

        Manual NumPy gradients of logistic loss are used instead of a PyTorch
        optimizer because tiny episodic problems are much faster on a CPU.
        The fitted coefficients are copied into nn.Parameter tensors.
        """
        x,y=_validate(self.x,self.y)
        model=PolynomialNeuralHead(x.shape[1],self.config.order)
        with torch.no_grad():
            phi=model.phi(torch.from_numpy(x)).numpy().astype(np.float64)
        design=np.concatenate([phi,np.ones((len(x),1))],axis=1)
        penalty=model.penalty.detach().numpy().astype(np.float64)
        penalized=np.concatenate([penalty,[0.]])
        theta=np.zeros(design.shape[1],dtype=np.float64)
        accel=theta.copy(); t=1.
        # global Lipschitz upper bound for logistic Hessian + L2
        lipschitz=.25*np.linalg.norm(design,2)**2/len(x)+2*self.config.l2
        rate=1/max(lipschitz,1e-7)
        for _ in range(self.config.steps):
            yz=y*(design@accel)
            # Stable sigmoid(-yz), clipping never affects input features.
            sig=1/(1+np.exp(np.clip(yz,-35,35)))
            grad=-(design.T@(y*sig))/len(x)
            grad[:-1]+=2*self.config.l2*accel[:-1]
            new=accel-rate*grad
            # Prox of weighted L1; bias is not penalized.
            new[:-1]=np.sign(new[:-1])*np.maximum(abs(new[:-1])-rate*self.config.l1*penalty,0.)
            new_t=(1+np.sqrt(1+4*t*t))/2
            accel=new+((t-1)/new_t)*(new-theta)
            theta=new;t=new_t
        with torch.no_grad():
            model.weight.copy_(torch.from_numpy(theta[:-1]).to(torch.float32))
            model.bias.copy_(torch.tensor(float(theta[-1])))
        model.eval()
        self.model=model
        self.fit_events+=1
        yz=y*(design@theta)
        self.last_training_loss=float(np.logaddexp(0.,-yz).mean()
            +self.config.l1*np.sum(abs(theta[:-1])*penalty)
            +self.config.l2*np.sum(theta[:-1]**2))
        return self

    def observe(self,conditions,measured_outcome):
        q=np.asarray(conditions,dtype=np.float32)
        if q.shape!=(self.x.shape[1],) or not np.isin(q,(-1,1)).all():raise ValueError('Bad measured conditions')
        if measured_outcome not in (-1,1):raise ValueError('Result must be an external -1 or +1')
        if np.any(np.all(self.x==q,axis=1)):raise ValueError('Repeated condition is not currently supported')
        self.x=np.concatenate([self.x,q[None,:]],axis=0)
        self.y=np.concatenate([self.y,np.array([measured_outcome],dtype=np.float32)])
        self.fit()
        return {'status':'neural_weights_refit_on_observation',
                'fit_events':self.fit_events,'measured_count':len(self.y),
                'may_update_world':False}

    @torch.no_grad()
    def probabilities(self,q):
        qq=np.asarray(q,dtype=np.float32)
        _validate(self.x,self.y,qq)
        return torch.sigmoid(self.model(torch.from_numpy(qq))).cpu().numpy().astype(np.float64)

    def save_state(self, path):
        """Persist measured episode plus fitted neural coefficients (no pickle)."""
        np.savez_compressed(path,x=self.x,y=self.y,
            weight=self.model.weight.detach().cpu().numpy(),
            bias=self.model.bias.detach().cpu().numpy(),
            config=np.array([self.config.steps,self.config.lr,self.config.l1,
                             self.config.l2,self.config.order],dtype=np.float64))

    @classmethod
    def load_state(cls,path):
        """Restore neural parameters and evidence without requiring an oracle."""
        with np.load(path,allow_pickle=False) as data:
            params=data['config']
            config=FitConfig(steps=int(params[0]),lr=float(params[1]),
                             l1=float(params[2]),l2=float(params[3]),order=int(params[4]))
            result=cls(data['x'],data['y'],config)
            with torch.no_grad():
                w=torch.from_numpy(data['weight'])
                b=torch.from_numpy(data['bias'])
                if w.shape!=result.model.weight.shape or b.shape!=result.model.bias.shape:
                    raise ValueError('Invalid saved neural weight shapes')
                result.model.weight.copy_(w)
                result.model.bias.copy_(b)
            return result

    def propose(self,q):
        qq=np.asarray(q,dtype=np.float32)
        if qq.ndim==1:qq=qq[None,:]
        p=self.probabilities(qq)
        return RepairResult('provisional_neural_repair',p,len(self.y),None,False)
