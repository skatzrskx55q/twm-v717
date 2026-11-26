"""OFFLINE synthetic law training and evaluation; NEVER imported by runtime model."""
from __future__ import annotations
from itertools import product
import numpy as np
import torch


def truth(x,family,indices,polarity=1):
    """A deliberately artificial binary benchmark, not a physical-world oracle."""
    vals=np.asarray(x)[:,list(indices)]
    if family=='parity':
        base=np.prod(vals,axis=1)
    elif family=='majority':
        base=np.where(vals.sum(axis=1)>0,1.,-1.)
    elif family=='and':
        base=np.where(np.all(vals==1,axis=1),1.,-1.)
    elif family=='random':
        raise ValueError('Random laws must be generated through a fixed truth table')
    else:raise ValueError(family)
    return np.asarray(polarity*base,dtype=np.float32)


def make_episode(rng,n=8,k=3,family='parity',support=30,holdout=8,noise=0.,force_mask=None):
    allx=np.asarray(list(product((-1.,1.),repeat=n)),np.float32)
    total=len(allx)
    if support+holdout>total:raise ValueError('support/holdout larger than world')
    perm=rng.permutation(total)
    ids=rng.choice(n,size=k,replace=False) if force_mask is None else np.array(force_mask)
    polarity=int(rng.choice([-1,1]))
    yy=truth(allx,family,ids,polarity)
    x=allx[perm[:support]]
    y=yy[perm[:support]].copy()
    if noise:
        flip=rng.random(support)<noise
        y[flip]*=-1
    q=allx[perm[support:support+holdout]]
    target=yy[perm[support:support+holdout]]
    mask=sum(1<<int(i) for i in ids)
    return x,y,q,target,mask,polarity


def random_table_episode(rng,n=8,support=30,holdout=8):
    allx=np.asarray(list(product((-1.,1.),repeat=n)),np.float32)
    labels=rng.choice([-1.,1.],size=len(allx))
    perm=rng.permutation(len(allx))
    return allx[perm[:support]],labels[perm[:support]].astype(np.float32),allx[perm[support:support+holdout]],labels[perm[support:support+holdout]].astype(np.float32)
