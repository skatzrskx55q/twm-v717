"""Joint neural transition. No teacher imports or semantic correction.

The explicit candidate grid, integer rounding and set update are representation
operations; no programmed precondition checks, stock clamping or effect templates.
"""
from dataclasses import replace
import numpy as np
import torch
from twm_v61.world import read_features
from twm_v63.world import check,relation_set,PREDICATES
from twm_v63.inference import pair_arrays
from .model import world_index

@torch.no_grad()
def predict(model, world, action, law, return_details=False):
    check(world,action,law)
    model.eval()
    device=next(model.parameters()).device
    slots=torch.from_numpy(read_features(world,action,law.numeric)).to(device)
    idx,feat,pairs=pair_arrays(world,action,law)
    signs, mag, event, edges=model.joint_outputs(
        slots,torch.from_numpy(idx).to(device),torch.from_numpy(feat).to(device),
        torch.tensor([action.actor],device=device),
        torch.zeros(len(world.stocks),device=device,dtype=torch.long))
    accepted=int(event.argmax(-1).item())
    signed=signs.argmax(-1).cpu().numpy()-1
    magnitude=np.rint(mag.squeeze(-1).cpu().numpy()).astype(np.int64)
    decisions=edges.argmax(-1).cpu().numpy()
    # Neural event decision gates all edits, as in inherited v6.3/v6.5.
    if not accepted:
        signed[:]=0;decisions[:]=0
    groups=[set(world.owns),set(world.links),set(world.nearby)]
    for (i,j,p),decision in zip(pairs,decisions):
        if decision==1:groups[p].add((i,j))
        elif decision==2:groups[p].discard((i,j))
    result=replace(world,stocks=tuple(int(v+s*m) for v,s,m in zip(world.stocks,signed,magnitude)),
                   owns=frozenset(groups[0]), links=frozenset(groups[1]),
                   nearby=frozenset(groups[2]))
    if return_details:
        return result,{'accepted':accepted,'neural_stock_edits':int(np.count_nonzero(signed*magnitude)),
                       'neural_relation_edits':int(np.count_nonzero(decisions))}
    return result
