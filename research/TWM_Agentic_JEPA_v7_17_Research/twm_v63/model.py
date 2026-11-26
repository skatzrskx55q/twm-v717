"""One jointly trained model: shared object embedding, resource and edge heads.

No teacher calls, predicate evaluation, or physics checks occur here.
The neural edge head predicts preserve/add/remove on candidate fact addresses.
"""
import torch
from torch import nn
from twm_v62.model import ScalarQuantitativeTransition

class JointTransition(nn.Module):
    EDGE_DIM=15

    def __init__(self,width=128):
        super().__init__()
        self.width=width
        self.numeric=ScalarQuantitativeTransition(width)
        self.edge_head=nn.Sequential(nn.Linear(width*2+self.EDGE_DIM,128),
                         nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,3))

    def numeric_outputs(self,slots):
        return self.numeric(slots)

    def event_logits(self,rows):
        return self.numeric.outcome_logits(rows)

    def edge_logits(self,slots,pairs,extras):
        h=self.numeric.slot_encoder(slots)
        return self.edge_head(torch.cat((h[pairs[:,0]],h[pairs[:,1]],extras),dim=-1))
