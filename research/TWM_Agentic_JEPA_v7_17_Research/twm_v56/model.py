"""v5.6 neural final-fact arbitration on top of frozen v5.5 joint predictor.

The model sees neural per-template outputs, never teacher transitions.
Add/delete conflicts are learned from final-world supervision, not settled by
hardcoded edit ordering at prediction time.
"""
from dataclasses import replace
import torch
from torch import nn
from torch.nn import functional as F
from twm_v55.model import JointTransition


class FinalFactModel(nn.Module):
    def __init__(self, dim=48):
        super().__init__()
        self.base = JointTransition(dim)
        # Aggregating max probabilities is a differentiable existential pooling
        # operator, NOT a rule for choosing add vs remove.
        self.arbitrator = nn.Sequential(nn.Linear(6, 32), nn.GELU(),
                                        nn.Linear(32, 32), nn.GELU(),
                                        nn.Linear(32, 3))

    def features(self, query, device='cpu'):
        # Evaluate each edit type in its counterfactual presence context.
        # The frozen v5.5 head was trained to suppress additions when a fact
        # already existed; that lost the signal needed at an add/delete alias.
        # Both evaluations are NEURAL predictions; neither enacts a rule.
        missing = replace(query, present=torch.zeros_like(query.present))
        existing = replace(query, present=torch.ones_like(query.present))
        add_prob = self.base(missing, device).softmax(-1)
        del_prob = self.base(existing, device).softmax(-1)
        indices = query.atom_indices.to(device).repeat_interleave(query.effects)
        n = len(query.atoms)
        add_flat = add_prob.reshape(-1,3)
        del_flat = del_prob.reshape(-1,3)
        pooled_add = torch.zeros((n,3), device=device, dtype=add_prob.dtype)
        pooled_del = torch.zeros((n,3), device=device, dtype=del_prob.dtype)
        pooled_add.scatter_reduce_(0,indices[:,None].expand(-1,3),add_flat,
                                   reduce='amax',include_self=True)
        pooled_del.scatter_reduce_(0,indices[:,None].expand(-1,3),del_flat,
                                   reduce='amax',include_self=True)
        p = torch.zeros((n,), device=device)
        p.scatter_reduce_(0, query.atom_indices.to(device),
                          query.present.to(device).squeeze(-1),
                          reduce='amax', include_self=True)
        a = pooled_add[:,1]
        r = pooled_del[:,2]
        unchanged = 0.5*(pooled_add[:,0]+pooled_del[:,0])
        return torch.stack((a, r, unchanged, p, a*r, a-r), dim=-1)

    def forward(self, query, device='cpu'):
        return self.arbitrator(self.features(query,device))

    def loss(self, query, final_labels, weights=(1.,14.,14.)):
        y = self(query)
        return F.cross_entropy(y,final_labels.to(y.device),
                               weight=y.new_tensor(weights))
