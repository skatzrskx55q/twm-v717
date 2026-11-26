"""Neural semantic prediction. No oracle, no symbolic condition application.

The cartesian candidate set is a representation/scanning limit of this first
joint prototype, NOT a symbolic instantiation of known rule effects.
"""
from dataclasses import replace
import numpy as np
import torch
from twm_v61.world import read_features
from .world import check,REL_MODES,PREDICATES,relation_set


def pair_arrays(world,action,law, pairs=None):
    n=len(world.stocks)
    if pairs is None:
        pairs=[(i,j,p) for p in range(3) for i in range(n) for j in range(n)]
    idx=np.asarray([(i,j) for i,j,p in pairs],dtype=np.int64).reshape(-1,2)
    feat=np.zeros((len(pairs),15),dtype=np.float32)
    a,s,d=action.actor,action.source,action.destination
    mode=REL_MODES.index(law.relation_mode)
    for t,(i,j,p) in enumerate(pairs):
        feat[t,0]=float((i,j) in relation_set(world,PREDICATES[p]))
        feat[t,1+p]=1.
        feat[t,4:7]=[float(i==r) for r in (a,s,d)]
        feat[t,7:10]=[float(j==r) for r in (a,s,d)]
        feat[t,10]=float(i==j)
        feat[t,11+mode]=1.
    return idx,feat,pairs

@torch.no_grad()
def predict(model,world,action,law,return_details=False):
    check(world,action,law)
    model.eval()
    device=next(model.parameters()).device
    slot=torch.from_numpy(read_features(world,action,law.numeric)).to(device)
    signs,mag=model.numeric_outputs(slot)
    pred_sign=signs.argmax(-1).cpu().numpy()-1
    amounts=np.rint(mag.squeeze(-1).cpu().numpy()).astype(np.int64)
    accept=int(model.event_logits(slot[action.actor:action.actor+1]).argmax(-1).item())
    idx,extra,pairs=pair_arrays(world,action,law)
    logits=model.edge_logits(slot,torch.from_numpy(idx).to(device),torch.from_numpy(extra).to(device))
    decisions=logits.argmax(-1).cpu().numpy()
    if not accept:
        decisions[:]=0;pred_sign[:]=0
    owns=set(world.owns);links=set(world.links);near=set(world.nearby)
    sets=(owns,links,near)
    for (i,j,p),pred in zip(pairs,decisions):
        if pred==1:sets[p].add((i,j))
        elif pred==2:sets[p].discard((i,j))
    next_world=replace(world,stocks=tuple(int(v+s*m) for v,s,m in zip(world.stocks,pred_sign,amounts)),
                       owns=frozenset(owns),links=frozenset(links),nearby=frozenset(near))
    if return_details:
        return next_world,{'accepted':accept,'predicted_nonzero_deltas':int(np.count_nonzero(pred_sign*amounts)),
                            'proposed_relation_edits':int(np.count_nonzero(decisions))}
    return next_world
