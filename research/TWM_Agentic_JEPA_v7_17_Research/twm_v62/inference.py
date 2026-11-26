"""Neural-only semantic transition. No teacher and no post-hoc physical repair."""
from dataclasses import replace
import torch
import numpy as np
from twm_v61.world import read_features

@torch.no_grad()
def predict(model, world, action, law):
    model.eval()
    features=torch.from_numpy(read_features(world,action,law))
    device=next(model.parameters()).device
    features=features.to(device)
    sign_logits,mag=model(features)
    signs=sign_logits.argmax(-1).cpu().numpy()-1
    magnitudes=np.rint(mag.cpu().numpy()).astype(np.int64)
    # A network may predict an invalid magnitude; do not clip to stock/capacity.
    edits=signs*magnitudes
    outcome=int(model.outcome_logits(features[:1]).argmax(-1).item())
    if outcome==0: edits=np.zeros_like(edits)
    return replace(world,stocks=tuple(int(q+d) for q,d in zip(world.stocks,edits)))
