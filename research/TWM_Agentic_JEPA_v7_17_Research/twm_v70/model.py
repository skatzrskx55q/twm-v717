"""Neural rule-conditioned ground-fact editor.

Infrastructure resolves exact symbol references and retrieves presence of atomic
facts; it does NOT evaluate condition conjunction, gate actions, or apply a
semantic rule engine during prediction. The network predicts each edit class.

IMPORTANT: effect address comes from the parsed rule and role binding, and this
experiment only supports a bounded binary-relation grammar. It is *not* the
full model required by the TWM manifesto.
"""
import torch
from torch import nn
from torch.nn import functional as F

MAX_CONDITIONS = 4

class RuleEditor(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.atom = nn.Sequential(nn.Linear(2, width), nn.GELU(), nn.Linear(width, width), nn.GELU())
        self.conjunction = nn.Sequential(nn.Linear(width * 2 + 1, width), nn.GELU(), nn.Linear(width, width), nn.GELU())
        self.final = nn.Sequential(nn.Linear(width + 3, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 3))

    def forward(self, condition, active, extra):
        # condition: [batch, 4, 2] -> (observed presence, required presence)
        # active: [batch, 4]. Inactive slots do not influence representation.
        atom = self.atom(condition)
        mask = active.unsqueeze(-1)
        summed = (atom * mask).sum(dim=1)
        masked = atom.masked_fill(mask < 0.5, -1e4)
        maximum = masked.max(dim=1).values
        counts = active.sum(dim=1, keepdim=True)
        agg = self.conjunction(torch.cat((summed,maximum,counts),dim=-1))
        return self.final(torch.cat((agg,extra),dim=-1))

    def predict(self, condition,active,extra):
        self.eval()
        with torch.no_grad():
            return self(condition,active,extra).argmax(-1)


def label_for_bits(present, required, active, is_target, polarity, currently_present):
    """TRAINING REFERENCE ONLY. Never called by predict_world()."""
    valid = ((present == required) | ~active).all(dim=-1)
    activated = valid & is_target
    result = torch.zeros_like(activated,dtype=torch.long)
    result[activated & polarity] = 1
    result[activated & ~polarity] = 2
    return result
