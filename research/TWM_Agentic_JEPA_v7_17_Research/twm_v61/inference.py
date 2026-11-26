"""No teacher imports. No symbolic precondition or semantic effect rules.

argmax picks the NEURAL delta; decoding applies that predicted delta to
its corresponding resource coordinate. No clamping, oracle correction, or
manual preservation override. Invalid predicted physical states remain errors.
"""
from dataclasses import replace
import numpy as np
import torch
from .world import read_features, MAX_AMOUNT

@torch.no_grad()
def predict(model,world,action,law):
    model.eval()
    x=torch.from_numpy(read_features(world,action,law))
    device=next(model.parameters()).device
    edits=(model(x.to(device)).argmax(-1).cpu().numpy()-MAX_AMOUNT)
    # Optional learned event head: a NEURAL global outcome, not a symbolic
    # test of q>=amount or ownership. A rejection decodes to zero edits.
    if hasattr(model,'outcome_logits'):
        neural_accept=int(model.outcome_logits(x[:1].to(device)).argmax(-1).item())
        if neural_accept==0:
            edits=np.zeros_like(edits)
    states=tuple(int(v+e) for v,e in zip(world.stocks,edits))
    return replace(world,stocks=states)

def is_physically_valid(world):
    return all(0<=s<=cap for s,cap in zip(world.stocks,world.capacities))
