"""Synthetic binary-world law family and reproducible episodes.

Generator defines ground truth only for TRAIN / EVALUATION. Do not import this
module into the predictor's runtime logic. Each task has variable-length
binary conditions and a single binary change event, not an arbitrary world.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
import numpy as np

MAX_FACTORS = 8

@dataclass(frozen=True)
class Law:
    kind: str
    clauses: tuple[tuple[tuple[int, bool], ...], ...]
    n: int

    def evaluate(self, row):
        row=tuple(int(v) for v in row)
        clauses=[all(bool(row[i]) == sign for i,sign in clause)
                 for clause in self.clauses]
        if self.kind == 'dnf': return int(any(clauses))
        if self.kind == 'xor': return int(sum(clauses)%2 != 0)
        if self.kind == 'xnor': return int(sum(clauses)%2 == 0)
        raise ValueError(self.kind)


def law(rng,n,kind='train'):
    if kind == 'train':
        kind = str(rng.choice(['dnf','dnf','dnf','xor']))
    if kind == 'ood':
        kind = str(rng.choice(['xor','xnor']))
        size = min(3,n)
        chosen=rng.choice(n,size=size,replace=False)
        return Law(kind,tuple(((int(i),True),) for i in chosen),n)
    if kind in ('xor','xnor'):
        chosen=rng.choice(n,size=min(2,n),replace=False)
        return Law(kind,tuple(((int(i),True),) for i in chosen),n)
    count = int(rng.integers(1,3))
    clauses=[]
    for _ in range(count):
        k=int(rng.integers(1,min(3,n)+1))
        chosen=rng.choice(n,size=k,replace=False)
        clauses.append(tuple((int(i),bool(rng.integers(0,2))) for i in chosen))
    return Law('dnf',tuple(clauses),n)


def make_episode(rng,n,n_obs=12,kind='train',max_factors=MAX_FACTORS,
                 *,noise=0,balanced=False):
    """Support is sampled without replacement; queries are truly UNOBSERVED.

    Condition names have no semantic content. Coordinate order can be freely
    permuted by permuting support/query and law variable references together.
    """
    if n<2 or n>max_factors: raise ValueError('Unsupported number of conditions')
    all_x=np.array(tuple(product((0,1),repeat=n)),dtype=np.int8)
    if n_obs<2 or n_obs>=len(all_x):raise ValueError('Need 2<=n_obs<2**n')
    target_law=law(rng,n,kind)
    perm=rng.permutation(len(all_x))
    obs_indices=perm[:n_obs]
    query_index=int(perm[n_obs])
    obs=all_x[obs_indices]
    y=np.array([target_law.evaluate(row) for row in obs],dtype=np.float32)
    true_y=int(target_law.evaluate(all_x[query_index]))
    if noise:
        corruption=rng.random(len(y))<noise
        y=np.where(corruption,1-y,y)
    x=np.zeros((n_obs,max_factors),dtype=np.float32)
    q=np.zeros(max_factors,dtype=np.float32)
    x[:,:n]=obs*2-1
    q[:n]=all_x[query_index]*2-1
    return (x,y*2-1,q,n,true_y,tuple(map(tuple,obs)),tuple(all_x[query_index]),target_law)


def batch(rng,batch_size=64,n_range=(3,5),support_range=(6,18),kind='train',noise=0):
    episodes=[]
    for _ in range(batch_size):
        n=int(rng.integers(n_range[0],n_range[1]+1))
        max_obs=(1<<n)-1
        low=min(support_range[0],max_obs)
        high=min(support_range[1],max_obs)
        k=int(rng.integers(low,high+1))
        episodes.append(make_episode(rng,n,k,kind,noise=noise))
    K=max(len(e[1]) for e in episodes)
    X=np.zeros((batch_size,K,MAX_FACTORS),dtype=np.float32)
    Y=np.zeros((batch_size,K),dtype=np.float32)
    M=np.zeros((batch_size,K),dtype=np.float32)
    Q=np.zeros((batch_size,MAX_FACTORS),dtype=np.float32)
    N=np.zeros(batch_size,dtype=np.int64)
    T=np.zeros(batch_size,dtype=np.float32)
    for i,(x,y,q,n,t,*_) in enumerate(episodes):
        X[i,:len(y)]=x; Y[i,:len(y)]=y; M[i,:len(y)]=1; Q[i]=q; N[i]=n; T[i]=t
    import torch
    return tuple(torch.from_numpy(x) for x in (X,Y,M,Q,N,T)),episodes
