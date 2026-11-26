"""Pure neural selection. No reference or legality/collision resolution.

Typed edit serialization uses declared law amounts and output predicates,
following v7.5/v7.6. It does not infer whether edits are valid.
"""
import torch
from .world import write_joint

def select(model,m,threshold=.5):
    with torch.no_grad():
        logits,locations=model(m)
        choices=tuple(loc for loc,score in zip(locations,logits.sigmoid()) if float(score)>threshold)
    return choices

def predict(model,m,threshold=.5):
    return write_joint(m,select(model,m,threshold))[:2]

def diagnose(model,m,threshold=.5):
    return write_joint(m,select(model,m,threshold))
