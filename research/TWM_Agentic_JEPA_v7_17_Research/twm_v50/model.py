"""Unified, differentiable relational transition model with an EMA JEPA target.

This module NEVER imports the synthetic oracle, hard-coded rules, or training data.
The output predicts *which entity-state facts change*; it doesn't receive lists
of correct post-state atoms or effect destinations from the environment.
"""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F


class RelationalLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.rel = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(5))
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, edges, mask):
        messages = 0
        for r, transform in enumerate(self.rel):
            # Sum of typed incoming messages; no hidden path length, no ground-truth mapping.
            messages = messages + torch.bmm(edges[:, r], transform(x))
        update = self.gate(torch.cat((x, messages), dim=-1))
        return self.norm(x + update) * mask.unsqueeze(-1)


class StateEncoder(nn.Module):
    def __init__(self, dim, state_depth=2):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(4, dim), nn.GELU(), nn.Linear(dim, dim))
        self.layers = nn.ModuleList(RelationalLayer(dim) for _ in range(state_depth))

    def forward(self, feature, edges, mask):
        # State observations: node type and the currently true/false fact.
        h = self.project(feature[..., :4]) * mask.unsqueeze(-1)
        for layer in self.layers:
            h = layer(h, edges, mask)
        return h


class UnifiedWorldModel(nn.Module):
    """ONE joint encoder/transition/decoder plus optional EMA latent objective.

    Inference is precisely `predict_bits` -> predicted atomic edits. The EMA
    encoder and true future state are NEVER consulted during inference.
    """
    def __init__(self, dim=48, graph_depth=4, state_depth=2, ema=0.99):
        super().__init__()
        self.online = StateEncoder(dim, state_depth)
        self.target = deepcopy(self.online)
        for param in self.target.parameters():
            param.requires_grad_(False)
        self.action_embed = nn.Linear(4, dim)
        self.transition = nn.ModuleList(RelationalLayer(dim) for _ in range(graph_depth))
        self.edit_head = nn.Sequential(nn.Linear(dim * 2 + 1, dim), nn.GELU(), nn.Linear(dim, 1))
        self.latent_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.ema = ema

    def forward(self, features, edges, mask, target_bits=None):
        node_state = self.online(features, edges, mask)
        action_info = torch.cat((features[..., 4:7], features[..., 7:8]), dim=-1)
        # All nodes know the action kind; only its argument carries the target flag.
        hidden = node_state + self.action_embed(action_info)
        for layer in self.transition:
            hidden = layer(hidden, edges, mask)
        flip_logits = self.edit_head(torch.cat((hidden, node_state, features[..., 3:4]), -1)).squeeze(-1)
        result = {'flip_logits': flip_logits, 'latent': self.latent_head(hidden)}
        if target_bits is not None:
            target_feats = features.clone()
            target_feats[..., 3] = target_bits
            with torch.no_grad():
                result['target_latent'] = self.target(target_feats, edges, mask)
        return result

    def loss(self, features, edges, before, after, mask, jepa_weight=0.1, positive_weight=4.):
        result = self(features, edges, mask, after if jepa_weight else None)
        edits = (before != after).float()
        point_loss = F.binary_cross_entropy_with_logits(result['flip_logits'], edits,
                                                         reduction='none',
                                                         pos_weight=torch.tensor(positive_weight, device=before.device))
        supervised = (point_loss * mask.float()).sum() / mask.float().sum().clamp_min(1.)
        loss_latent = torch.zeros_like(supervised)
        if jepa_weight:
            pred = F.normalize(result['latent'], dim=-1)
            target = F.normalize(result['target_latent'], dim=-1)
            loss_latent = (((pred-target)**2).sum(-1)*mask.float()).sum()/mask.float().sum().clamp_min(1.)
        return supervised + jepa_weight*loss_latent, {'edit': supervised.detach(), 'jepa': loss_latent.detach()}

    @torch.no_grad()
    def update_ema(self):
        for target, online in zip(self.target.parameters(), self.online.parameters()):
            target.lerp_(online, 1-self.ema)
        for target, online in zip(self.target.buffers(), self.online.buffers()):
            target.copy_(online)

    @torch.no_grad()
    def predict_bits(self, features, edges, mask, threshold=0.5):
        self.eval()
        scores = torch.sigmoid(self(features, edges, mask)['flip_logits'])
        old = (features[..., 3] > .5)
        new = old.logical_xor(scores >= threshold)
        return new.int() * mask.int(), scores
