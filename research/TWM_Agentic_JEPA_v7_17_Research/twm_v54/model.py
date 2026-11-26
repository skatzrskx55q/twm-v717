"""Learned matching of free-variable pointers to observed graph facts."""
import torch
from torch import nn
from torch.nn import functional as F


class RelationalPointer(nn.Module):
    def __init__(self, dim=48):
        super().__init__()
        self.dim = dim
        self.fact_match = nn.Sequential(nn.Linear(10, dim), nn.GELU(),
                                        nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.conditions = nn.Sequential(nn.Linear(4, dim), nn.GELU(),
                                        nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))

    def forward(self, features, fact_mask, clause_mask, entity_mask):
        # The network learns how separate identity matches combine into a real
        # graph relation. Max is a differentiable existential attention pool.
        match = self.fact_match(features).squeeze(-1)  # [B,N,K,S]
        valid_facts = fact_mask[:, None, None, :]
        support = match.masked_fill(~valid_facts, -1e4).max(-1).values
        support = torch.where(fact_mask.any(-1)[:,None,None], support, -20.)
        learned_truth = support.sigmoid()
        clauses = clause_mask[:, None, :].expand_as(learned_truth)
        count = clauses.sum(-1).clamp(min=1)
        mean = (learned_truth * clauses).sum(-1) / count
        mn = learned_truth.masked_fill(~clauses, 1.).min(-1).values
        mx = learned_truth.masked_fill(~clauses, 0.).max(-1).values
        logit = self.conditions(torch.stack([mean, mn, mx,
                                            count.float().expand_as(mean)/6.], -1)).squeeze(-1)
        # Models with invalid slots cannot select those entities.
        return logit.masked_fill(~entity_mask, -20.)

    def loss(self, inputs, labels, pos_weight=5.):
        logits = self(*inputs)
        mask = inputs[-1]
        point = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction='none',
                                                   pos_weight=logits.new_tensor(pos_weight))
        return (point * mask).sum() / mask.sum().clamp(min=1)
