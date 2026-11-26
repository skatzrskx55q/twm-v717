"""Differentiable, variable-cardinality in-context conditional predictor.

Learned polynomial kernel weights and neural logit calibration. This network
learns a REGULARIZED INDUCTIVE BIAS for functions of a variable-length set of
binary conditions, not laws of arbitrary worlds. No truth tables, rule IDs,
or oracle labels are accepted at inference. `provisional` is NOT permission to
mutate a predicted world. A held-out query is not certified by the model.

Nonlearnable polynomial feature expansion encodes a restricted (degree <= 3)
inductive bias. The kernel regression step is differentiable, not a disguised
arbitrary law interpreter. A strong untrained kernel control MUST be reported.
"""
from __future__ import annotations
from itertools import combinations
import math
import torch
from torch import nn

MAX_FACTORS=8
TERM_GROUPS = (((),), tuple((i,) for i in range(MAX_FACTORS)),
               tuple(combinations(range(MAX_FACTORS),2)),
               tuple(combinations(range(MAX_FACTORS),3)))


def features(x,n,weights):
    """[B,K,8] -> [B,K,93] shared numerical features, no semantically hardcoded laws."""
    if x.ndim != 3 or x.shape[-1] != MAX_FACTORS:
        raise ValueError('support/query must be [batch, steps, 8]')
    outs=[]
    for order,terms in enumerate(TERM_GROUPS):
        if order==0:
            terms_features=torch.ones((*x.shape[:2],1),dtype=x.dtype,device=x.device)
        else:
            terms_features=torch.stack([x[:,:,list(t)].prod(dim=-1) for t in terms],dim=-1)
        d = n.to(x.dtype)
        denom = torch.ones_like(d)
        for v in range(order):denom = denom*(d-v)/(v+1)
        # No division by zero for inactive orders.
        scale=torch.sqrt(torch.nn.functional.softplus(weights[order]) / denom.clamp(min=1))
        outs.append(terms_features*scale[:,None,None])
    return torch.cat(outs,dim=-1)


class NeuralCompositionalPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        # small genuine trainable meta-learner; kernel is derived from these weights
        self.log_kernel_weights=nn.Parameter(torch.tensor([0.,0.,-0.5,-1.5]))
        self.log_ridge=nn.Parameter(torch.tensor(-0.5))
        self.log_temperature=nn.Parameter(torch.tensor(1.2))
        self.calibration=nn.Sequential(nn.Linear(3,12),nn.Tanh(),nn.Linear(12,1))
        with torch.no_grad():
            self.calibration[-1].weight.mul_(0.05)
            self.calibration[-1].bias.zero_()

    def forward(self,X,y,mask,q,n):
        """Return logits, uncertainty proxy, point estimate for truly arbitrary n<=8.

        X:[B,K,8] in {-1,0,+1}; y:[B,K] in {-1,+1}, mask:[B,K];
        q:[B,8]; n:[B]. A zero-padded condition is NOT a third truth value.
        """
        if not (X.ndim==3 and y.shape==mask.shape==X.shape[:2]
                and q.shape==(X.shape[0],MAX_FACTORS) and n.shape==(X.shape[0],)):
            raise ValueError('Incompatible observation tensor shapes')
        if torch.any(n<2) or torch.any(n>MAX_FACTORS):raise ValueError('n outside 2..8')
        FX=features(X,n,self.log_kernel_weights)*mask[:,:,None]
        FQ=features(q[:,None,:],n,self.log_kernel_weights)[:,0,:]
        K=FX@FX.transpose(1,2)
        m=mask
        # Padding rows are decoupled from measured observations.
        ridge=torch.nn.functional.softplus(self.log_ridge)+0.005
        diag=ridge*m+(1-m)
        A=K+torch.diag_embed(diag)
        k=torch.bmm(FX,FQ[:,:,None]).squeeze(-1)
        invy=torch.linalg.solve(A,(y*m)[:,:,None]).squeeze(-1)
        point=(k*invy).sum(-1)
        invk=torch.linalg.solve(A,k[:,:,None]).squeeze(-1)
        variance=(FQ.square().sum(-1)-(k*invk).sum(-1)).clamp(min=0)
        # A soft correction learns calibration from observed evidence properties.
        obs_mean=(y*m).sum(-1)/m.sum(-1).clamp(min=1)
        extras=torch.stack([point,variance,obs_mean],dim=-1)
        logits=point*torch.nn.functional.softplus(self.log_temperature)*4 + self.calibration(extras).squeeze(-1)
        return logits,variance,point

    @torch.no_grad()
    def propose(self,X,y,query):
        """Single-task interface. Returns a hypothesis, not an applied transition."""
        import numpy as np
        X=np.asarray(X,dtype=np.float32)
        y=np.asarray(y,dtype=np.float32)
        query=np.asarray(query,dtype=np.float32)
        if X.ndim!=2 or len(y)!=len(X) or query.shape!=(X.shape[1],):
            raise ValueError('Need [observations,conditions], observations, query')
        d=X.shape[1]
        if not (2<=d<=MAX_FACTORS):raise ValueError('2-8 binary conditions')
        if len(X)<2:raise ValueError('At least two experiences are needed')
        if not (np.all((X==0)|(X==1)) and np.all((query==0)|(query==1)) and np.all((y==0)|(y==1))):
            raise ValueError('Only binary conditions/results are supported')
        support=np.zeros((1,len(X),MAX_FACTORS),dtype=np.float32)
        qq=np.zeros((1,MAX_FACTORS),dtype=np.float32)
        support[0,:,:d]=X*2-1
        qq[0,:d]=query*2-1
        a,b,c=self(torch.from_numpy(support),torch.from_numpy((y*2-1)[None]),
                   torch.ones(1,len(X)),torch.from_numpy(qq),torch.tensor([d]))
        probability=float(a.sigmoid()[0]);uncertainty=float(b[0]);
        measured=any(np.array_equal(row,query) for row in X)
        return {'effect_probability':probability,'prediction':int(probability>=.5),
                'uncertainty_proxy':uncertainty,'observed_query':bool(measured),
                'status':'provisional_unobserved' if not measured else 'estimated_observed',
                'may_update_world':False}


def baseline_probability(X,y,q,n,ridge=.5,weights=(1,1,.6,.25)):
    """FIXED kernel ridge comparison (not the learned network)."""
    w=torch.tensor([math.log(math.expm1(v)) for v in weights])
    fx=features(X,n,w)
    fq=features(q[:,None,:],n,w)[:,0,:]
    m=torch.ones_like(y)
    k=torch.bmm(fx,fq[:,:,None]).squeeze(-1)
    inv=torch.linalg.solve(fx@fx.transpose(1,2)+ridge*torch.eye(X.shape[1])[None],y[:,:,None]).squeeze(-1)
    return (k*inv).sum(-1)
