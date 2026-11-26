"""Neural-only conflict selection followed by typed state write-back.

No teacher/priorities sorting/legality checks/clamping in inference.
"""
import torch
from .world import apply_choice

def select(model,m):
    with torch.no_grad():
        logits,_,locations=model(m)
        chosen=int(logits.argmax().item())
    return None if chosen==len(locations) else locations[chosen]

def predict(model,m):
    return apply_choice(m,select(model,m))
