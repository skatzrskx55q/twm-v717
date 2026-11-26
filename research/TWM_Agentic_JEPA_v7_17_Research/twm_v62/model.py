"""Learned sign/magnitude transition. No symbolic predicate or effect evaluator.

Inductive bias: separate sign, magnitude and outcome prediction heads. The
magnitude is regressed as a continuous scalar, not chosen from the 13 fixed
classes of v6.1; the final integer conversion is representation decoding.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ScalarQuantitativeTransition(nn.Module):
    GLOBAL_FEATURES = (2,3,4,5,6,10,11,12,13,14,15,16,17,18)

    def __init__(self, width=128):
        super().__init__()
        self.width = width
        self.slot_encoder = nn.Sequential(nn.Linear(23,width),nn.GELU(),
                          nn.Linear(width,width),nn.GELU())
        self.sign_head = nn.Linear(width,3)  # decrease / unchanged / increase
        self.magnitude_head = nn.Sequential(nn.Linear(23,48),nn.GELU(),
                                            nn.Linear(48,1))
        self.outcome_head = nn.Sequential(nn.Linear(len(self.GLOBAL_FEATURES),width),
                           nn.GELU(),nn.Linear(width,width//2),nn.GELU(),
                           nn.Linear(width//2,2))

    def forward(self, features):
        h=self.slot_encoder(features)
        return self.sign_head(h), self.magnitude_head(features).squeeze(-1)

    def outcome_logits(self,features):
        return self.outcome_head(features[...,list(self.GLOBAL_FEATURES)])
