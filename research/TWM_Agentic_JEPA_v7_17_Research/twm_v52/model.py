"""Learned finite-set rule conditioner and neural edit classifier.

No oracle or hard-coded AND/OR/no-op transition is called at inference. The
training objective learns conjunction-like behavior from examples; performance
out of the training grammar is unproven. Names are never embeddings; only
bound-fact truth and declared candidate-address features are encoded.
"""
import torch
from torch import nn
from torch.nn import functional as F


class RuleConditionedModel(nn.Module):
    def __init__(self, dim=48):
        super().__init__()
        self.condition = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.rule = nn.Sequential(nn.Linear(dim + 1, dim), nn.GELU(),
                                  nn.Linear(dim, dim), nn.GELU())
        self.decoder = nn.Sequential(nn.Linear(dim + 3, dim), nn.GELU(),
                                     nn.Linear(dim, dim // 2), nn.GELU(),
                                     nn.Linear(dim // 2, 1))
        self.dim = dim

    def forward(self, conditions, condition_mask, candidates, candidate_mask):
        # Learned set aggregation, no Python boolean evaluator of rule clauses.
        encoded = self.condition(conditions) * condition_mask.unsqueeze(-1)
        summed = encoded.sum(dim=1)
        count = condition_mask.sum(dim=1, keepdim=True).float()
        context = self.rule(torch.cat((summed, count / 6.), dim=-1))
        context = context.unsqueeze(1).expand(-1, candidates.shape[1], -1)
        return self.decoder(torch.cat((context, candidates), dim=-1)).squeeze(-1)

    def loss(self, conditions, condition_mask, candidates, candidate_mask, edit_targets):
        logits = self(conditions, condition_mask, candidates, candidate_mask)
        loss = F.binary_cross_entropy_with_logits(logits, edit_targets, reduction='none')
        return (loss * candidate_mask).sum() / candidate_mask.sum().clamp(min=1)

    @torch.no_grad()
    def probabilities(self, conditions, condition_mask, candidates, candidate_mask):
        self.eval()
        return self(conditions, condition_mask, candidates, candidate_mask).sigmoid()
