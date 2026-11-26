"""Pure learned quantitative transition; 13-class signed edit prediction."""
import torch
from torch import nn
from .world import MAX_AMOUNT

class QuantitativeTransition(nn.Module):
    def __init__(self,width=128):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(23,width),nn.GELU(),nn.Linear(width,width),nn.GELU(),
                               nn.Linear(width,width//2),nn.GELU(),nn.Linear(width//2,2*MAX_AMOUNT+1))
    def forward(self,features):
        return self.net(features)

class GatedQuantitativeTransition(QuantitativeTransition):
    """Adds a learned action-outcome gate, never a symbolic condition checker.

    This head sees ONLY raw observed facts and numeric values. It is trained
    with a teacher event label; at inference gate==reject means no edits.
    There is no scripted sufficiency, capacity or relation rule.
    """
    GLOBAL_FEATURES = [2,3,4,5,6,10,11,12,13,14,15,16,17,18]
    def __init__(self,width=128):
        super().__init__(width)
        self.outcome_net=nn.Sequential(nn.Linear(len(self.GLOBAL_FEATURES),width//2),
                        nn.GELU(),nn.Linear(width//2,width//2),nn.GELU(),
                        nn.Linear(width//2,2))

    def outcome_logits(self,features):
        return self.outcome_net(features[...,self.GLOBAL_FEATURES])
