"""Learned interaction hypergraph over complete candidate-effect subsets.

The frozen v7.14 model supplies a prior energy and declarative candidate
features. New trainable terms explicitly score unary effects, selected/omitted
pairs, triples, and the whole chosen set. All compatibility and legality
judgments remain learned. No reference transition, conflict filter, priority
arbiter, clipping, or post-hoc state correction is used at inference.
"""
from itertools import combinations
import torch
from torch import nn
from twm_v714.model import load as load_v714
from twm_v78.model import binary_masks

class EffectInteractionEnergy(nn.Module):
    def __init__(self, parent_path='checkpoints_v714/checkpoint_842.pt', width=32, triples=True):
        super().__init__()
        self.parent_path = parent_path
        self.backbone = load_v714(parent_path)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()
        self.width = int(width)
        self.triples = bool(triples)
        # x (15) and the frozen neural prior (1) are candidate descriptors.
        self.node = nn.Sequential(nn.Linear(15, width), nn.GELU(), nn.Linear(width, width), nn.GELU())
        self.unary = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        # Pair descriptor: all/signed node combinations, selected/omitted node
        # pools, and directional/symmetric relation-address overlap features.
        self.pair = nn.Sequential(nn.Linear(width * 5 + 21, width * 2), nn.GELU(),
                                  nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 1))
        # Triple descriptor: all, selected and omitted node pools plus
        # selected-selected and selected-omitted relation overlap summaries.
        self.triple = nn.Sequential(nn.Linear(width * 3 + 16, width * 2), nn.GELU(),
                                    nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 1))
        self.whole = nn.Sequential(nn.Linear(width * 2 + 3, width), nn.GELU(),
                                   nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        # Exact initial parity with the parent; each head learns a residual.
        for head in (self.unary, self.pair, self.triple, self.whole):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.residual_scale = nn.Parameter(torch.tensor(1.0))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def features(self, world):
        return tuple(v.detach() if torch.is_tensor(v) else v for v in self.backbone.features(world))

    def energies(self, base, res, rel, x, p, prior):
        parent_scores = self.backbone.energies(base, res, rel, x, p, prior)
        n = x.shape[0]
        masks = binary_masks(n, x.device)  # [2^n, n]; exact subset search only
        h = self.node(torch.cat((x, prior[:, None]), dim=-1))
        scores = masks @ self.unary(h).flatten()
        # Each unordered pair gets a learned energy conditioned on its selection
        # pattern. The descriptor contains observations, not a rule-based verdict.
        for i, j in combinations(range(n), 2):
            hi, hj = h[i], h[j]
            pij, pji = p[i, j], p[j, i]
            all_nodes = hi + hj
            abs_nodes = torch.abs(hi - hj)
            product_nodes = hi * hj
            mi, mj = masks[:, i:i+1], masks[:, j:j+1]
            selected_nodes = mi * hi + mj * hj
            omitted_nodes = (1-mi) * hi + (1-mj) * hj
            rel_sum = (pij + pji).expand(len(masks), -1)
            rel_diff = torch.abs(pij - pji).expand(len(masks), -1)
            rel_selected = mi * mj * rel_sum
            rel_cross = mi * (1-mj) * pij + mj * (1-mi) * pji
            selected_count = (mi + mj) * 0.5
            pair_desc = torch.cat((all_nodes.expand(len(masks), -1),
                                   abs_nodes.expand(len(masks), -1),
                                   product_nodes.expand(len(masks), -1),
                                   selected_nodes, omitted_nodes, rel_sum, rel_diff,
                                   rel_selected, rel_cross, selected_count), dim=-1)
            scores = scores + self.pair(pair_desc).flatten()
        # Higher-order terms model dependencies among three effects that cannot
        # be represented as a sum of isolated pairwise interactions.
        if self.triples and n >= 3:
            for i, j, k in combinations(range(n), 3):
                hi, hj, hk = h[i], h[j], h[k]
                mi, mj, mk = masks[:, i:i+1], masks[:, j:j+1], masks[:, k:k+1]
                selected = mi * hi + mj * hj + mk * hk
                omitted = (1-mi) * hi + (1-mj) * hj + (1-mk) * hk
                all_nodes = (hi + hj + hk).expand(len(masks), -1)
                pij, pji = p[i,j], p[j,i]
                pik, pki = p[i,k], p[k,i]
                pjk, pkj = p[j,k], p[k,j]
                pair_all = (pij+pji+ pik+pki + pjk+pkj).expand(len(masks), -1)
                pair_selected = (mi*mj*(pij+pji) + mi*mk*(pik+pki) + mj*mk*(pjk+pkj))
                pair_cross = (mi*(1-mj)*pij + mj*(1-mi)*pji +
                              mi*(1-mk)*pik + mk*(1-mi)*pki +
                              mj*(1-mk)*pjk + mk*(1-mj)*pkj)
                count = (mi + mj + mk) / 3.0
                triple_desc = torch.cat((all_nodes, selected, omitted, pair_all,
                                         pair_selected, pair_cross, count), dim=-1)
                scores = scores + self.triple(triple_desc).flatten()
        selected = masks @ h
        omitted = (1-masks) @ h
        count = masks.sum(1, keepdim=True)
        pair_count = count * (count-1) / max(1, n*(n-1))
        whole_desc = torch.cat((selected / count.clamp(min=1),
                                omitted / (n-count).clamp(min=1),
                                count / n, count / 8.0, pair_count), dim=-1)
        scores = scores + self.whole(whole_desc).flatten()
        return parent_scores + self.residual_scale * scores

    def forward(self, world):
        base, res, rel, x, p, prior, loc = self.features(world)
        return self.energies(base, res, rel, x, p, prior), loc

    def selection(self, world):
        with torch.no_grad():
            scores, loc = self(world)
            mask = binary_masks(len(loc), scores.device)[int(scores.argmax().item())]
            return tuple(loc[i] for i in range(len(loc)) if mask[i] > .5)


def load(path):
    cfg = torch.load(path, map_location='cpu', weights_only=True)
    model = EffectInteractionEnergy(cfg['parent_path'], cfg['width'], cfg['triples'])
    model.load_state_dict(cfg['model'])
    model.eval()
    return model
