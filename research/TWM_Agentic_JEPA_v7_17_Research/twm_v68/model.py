"""Experimental address-local neural residual for relational fact edit prediction.

The proven v6.5 base is frozen. This head sees each candidate address, current
fact presence, object embeddings and base learned logits. It predicts a learned
logit correction, with exactly zero initial correction. This model does not
compute rule semantics with a Python executor. The candidate grid is explicit.
"""
import torch
from torch import nn
from twm_v63.model import JointTransition

class LocalFactTransition(nn.Module):
    def __init__(self, base=None, hidden=64):
        super().__init__()
        self.base=base if base is not None else JointTransition()
        self.hidden=hidden
        for p in self.base.parameters():p.requires_grad_(False)
        width=self.base.width
        # Addresses represented by two learned slot embeddings and raw predicate/
        # role/law indicators. Logits are outputs of the inherited neural model.
        self.edge_residual=nn.Sequential(
            nn.Linear(2*width+15+3+3,hidden),nn.GELU(),
            nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,3))
        nn.init.zeros_(self.edge_residual[-1].weight)
        nn.init.zeros_(self.edge_residual[-1].bias)

    def numeric_outputs(self, slots): return self.base.numeric_outputs(slots)
    def event_logits(self,rows):return self.base.event_logits(rows)
    def edge_logits(self,slots,idx,extras):
        with torch.no_grad():
            h=self.base.numeric.slot_encoder(slots)
            logits=self.base.edge_head(torch.cat((h[idx[:,0]],h[idx[:,1]],extras),dim=-1))
        feats=torch.cat((h[idx[:,0]],h[idx[:,1]],extras,logits,logits.softmax(-1)),dim=-1)
        return logits+self.edge_residual(feats)
