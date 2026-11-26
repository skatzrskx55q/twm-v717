"""Neural selection of effect addresses AND operation from a large atom universe.

Individual predicate/argument equality signals are *features*, not complete
symbolic matching. The model must learn their joint interpretation and the
conditional world dynamics. No oracle, teacher transition, grounded effect
pointer, or symbolic satisfaction function is ever invoked during prediction.
"""
import torch
from torch import nn
from torch.nn import functional as F


class AddressSelector(nn.Module):
    def __init__(self, dim=48):
        super().__init__()
        self.dim = dim
        self.condition = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.rule = nn.Sequential(nn.Linear(dim + 1, dim), nn.GELU(),
                                  nn.Linear(dim, dim), nn.GELU())
        self.match = nn.Sequential(nn.Linear(12, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU())
        self.decoder = nn.Sequential(nn.Linear(dim * 2 + 2, dim), nn.GELU(),
                                     nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 3))

    def forward(self, conditions, condition_mask, candidates, candidate_mask, effects, effect_mask):
        condition_emb = self.condition(conditions) * condition_mask.unsqueeze(-1)
        context = self.rule(torch.cat([condition_emb.sum(1),
                          condition_mask.sum(1, keepdim=True).float() / 6], -1))
        match_emb = self.match(effects)  # [B,C,E,D]
        # Mask nonexistent effect slots, avoiding padded slots influencing max.
        mask = effect_mask[:, None, :, None]
        pooled = match_emb.masked_fill(~mask, -1e4).max(2).values
        pooled = torch.where(effect_mask.any(1)[:, None, None], pooled, torch.zeros_like(pooled))
        expanded = context[:, None].expand(-1, candidates.shape[1], -1)
        return self.decoder(torch.cat([expanded, pooled, candidates], -1))

    def loss(self, conditions, condition_mask, candidates, candidate_mask, effects, effect_mask, targets,
             positive_weight=12.):
        logits = self(conditions, condition_mask, candidates, candidate_mask, effects, effect_mask)
        loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction='none',
                               weight=logits.new_tensor([1., positive_weight, positive_weight]))
        return (loss * candidate_mask).sum() / candidate_mask.sum().clamp(min=1)

    @torch.no_grad()
    def probabilities(self, *inputs):
        self.eval()
        return self(*inputs).softmax(-1)
