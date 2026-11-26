"""Diagnostic neural ensemble: combine learned head distributions, NO teacher.

This is explicitly a multi-checkpoint research baseline, *not* evidence that a
single unified TWM has learned the task. No hand-coded admissibility or stock
limits are applied.
"""
import torch
from torch import nn
from twm_v63.evaluate import load

class NeuralEnsemble(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members=nn.ModuleList(members)
        if len(members)<2:raise ValueError('at least two learned members')
    def numeric_outputs(self,slots):
        outputs=[m.numeric_outputs(slots) for m in self.members]
        # Softmax averaging = probability mixture of learned classifiers.
        probs=torch.stack([x.softmax(-1) for x,_ in outputs]).mean(0)
        signs=torch.log(probs.clamp_min(1e-8))
        mag=torch.stack([m for _,m in outputs]).mean(0)
        return signs,mag
    def event_logits(self,rows):
        probs=torch.stack([m.event_logits(rows).softmax(-1) for m in self.members]).mean(0)
        return torch.log(probs.clamp_min(1e-8))
    def edge_logits(self,slots,pairs,extras):
        probs=torch.stack([m.edge_logits(slots,pairs,extras).softmax(-1) for m in self.members]).mean(0)
        return torch.log(probs.clamp_min(1e-8))

def load_ensemble(paths):
    model=NeuralEnsemble([load(path) for path in paths]);model.eval();return model
