"""INTENTIONALLY SYMBOLIC restricted version-space comparator, NOT TWM inference.

Enumerates simple conjunctions (up to 3 literals), pairwise disjunctions and
pairwise XOR/XNOR. It is not exhaustive over arbitrary new laws.
"""
from __future__ import annotations
from functools import lru_cache
from itertools import combinations,product
import numpy as np

@lru_cache(None)
def candidate_tables(n):
    X=np.array(list(product((0,1),repeat=n)),dtype=np.int8)
    tables={}
    for k in range(1,min(3,n)+1):
        for ix in combinations(range(n),k):
            for signs in product((0,1),repeat=k):
                z=np.all(X[:,ix]==np.array(signs)[None],axis=1)
                tables[tuple(z)]=z
    for a,b in combinations(range(n),2):
        for sa,sb in product((0,1),repeat=2):
            z=np.logical_or(X[:,a]==sa,X[:,b]==sb)
            tables[tuple(z)]=z
        z=X[:,a]!=X[:,b]
        tables[tuple(z)]=z
        tables[tuple(~z)]=~z
    tables[tuple(np.zeros(len(X),dtype=bool))]=np.zeros(len(X),dtype=bool)
    tables[tuple(np.ones(len(X),dtype=bool))]=np.ones(len(X),dtype=bool)
    return X,np.stack(list(tables.values())).astype(np.int8)


def predict(X,y,q):
    X=np.asarray(X,dtype=np.int8);y=np.asarray(y,dtype=np.int8);q=np.asarray(q,dtype=np.int8)
    n=X.shape[1]
    all_x,hyp=candidate_tables(n)
    # Input is a binary coordinate string; indexing is REPRESENTATION, not world semantics.
    powers=(1<<np.arange(n-1,-1,-1))
    ii=(X*powers).sum(-1);query_ix=int(q@powers)
    mismatch=(hyp[:,ii]!=y[None]).sum(-1)
    survivors=hyp[mismatch==mismatch.min()]
    return int(survivors[:,query_ix].mean()>=.5),int(mismatch.min()),len(survivors)
