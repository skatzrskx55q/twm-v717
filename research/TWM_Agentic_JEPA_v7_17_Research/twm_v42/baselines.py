"""Non-neural observed-only diagnostic CONTROL (nearest-neighbor leave-one-out).

Used in training metadata and evaluations, NOT by the TWM runtime inference
path. No ground-truth law is consulted.
"""
import torch

@torch.no_grad()
def nearest_neighbor_loo_error(X,y,mask,n):
    B,K,_=X.shape
    active=(torch.arange(8)[None,:].to(X.device)<n[:,None])
    distance=((X[:,:,None,:]!=X[:,None,:,:])&active[:,None,None,:]).float().sum(-1)
    valid_neighbors=(mask[:,None,:]>.5)&(~torch.eye(K,device=X.device,dtype=torch.bool)[None])
    distance=torch.where(valid_neighbors,distance,torch.full_like(distance,99.))
    minimum=distance.min(-1).values
    ties=(distance==minimum[:,:,None])&valid_neighbors
    average=(y[:,None,:]*ties).sum(-1)/ties.sum(-1).clamp(min=1)
    guessed=(average>=0)
    correct=(y>=0)
    tested=mask>.5
    return ((guessed!=correct)&tested).float().sum(-1)/tested.float().sum(-1).clamp(min=1)
