"""Trainable, shared-context residual adjustment for event, stock edits and edge edits.

Base TWM is frozen; residual heads see the same neural event context and are
jointly trained on full-transition labels. No reference physics at runtime.
"""
import torch
from torch import nn
from twm_v63.model import JointTransition


class CoupledTransition(nn.Module):
    def __init__(self, base=None, width=64):
        super().__init__()
        self.base = base if base is not None else JointTransition()
        for p in self.base.parameters():
            p.requires_grad_(False)
        # 23 actor-state features + 2 baseline event logits + three mean sign probs.
        self.context = nn.Sequential(nn.Linear(28, width), nn.GELU(),
                                     nn.Linear(width, width), nn.Tanh())
        self.event_delta = nn.Linear(width, 2)
        self.sign_delta = nn.Sequential(nn.Linear(width+23+3,64),nn.GELU(),nn.Linear(64,3))
        self.edge_delta = nn.Sequential(nn.Linear(width+15+3,64),nn.GELU(),nn.Linear(64,3))
        # Start with exactly the inherited predictor; any change must be learned.
        for head in (self.event_delta,self.sign_delta[-1],self.edge_delta[-1]):
            nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)

    def joint_outputs(self, slots, pair_idx, edge_features, event_idx, world_idx):
        with torch.no_grad():
            sign, magnitude = self.base.numeric_outputs(slots)
            event = self.base.event_logits(slots[event_idx])
            edge = self.base.edge_logits(slots,pair_idx,edge_features)
        nw = len(event_idx)
        means = torch.zeros(nw,3,device=slots.device,dtype=slots.dtype)
        means.index_add_(0,world_idx,sign.softmax(-1))
        counts = torch.bincount(world_idx,minlength=nw).clamp(min=1).to(slots.dtype).unsqueeze(-1)
        means = means/counts
        summary = torch.cat([slots[event_idx],event,means],dim=-1)
        context = self.context(summary)
        event = event+self.event_delta(context)
        slot_features = torch.cat([context[world_idx],slots,sign.softmax(-1)],dim=-1)
        sign=sign+self.sign_delta(slot_features)
        pair_features=torch.cat([context[world_idx[pair_idx[:,0]]],
                                 edge_features,edge.softmax(-1)],dim=-1)
        edge=edge+self.edge_delta(pair_features)
        return sign,magnitude,event,edge


def world_index(sizes,device):
    return torch.repeat_interleave(torch.arange(len(sizes),device=device),
                                   torch.as_tensor(sizes,device=device))
