"""v4.8 inference: deeper recurrent relation alignment with validated inputs.

No synthetic tasks, oracle, hidden correspondence, target candidates or rules
are imported. Inference only reads observable before/after, target and action.
Extending hop count is an architectural *computation* change, not training.
"""
from pathlib import Path
import torch
from twm_v47.model import ValidatedGraphTransition, transition_predict


def load(weights='checkpoints/twm_v48_graph.pt', hops=None):
    d=torch.load(weights,map_location='cpu',weights_only=True)
    if d['version'] not in ('twm_v46','twm_v48'):
        raise ValueError('unsupported graph checkpoint')
    model=ValidatedGraphTransition(hops=d['hops'] if hops is None else hops,
                                   hidden=d['hidden'])
    model.load_state_dict(d['state_dict']);model.eval()
    return model
