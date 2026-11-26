"""TWM v2.2: calibrated trainable matching, with no oracle at inference.

The new monotone feature penalty makes partial tuple matches less attractive.
This is a learnable comparator over observable identity/arity features, not a
rule evaluator. It still has to learn fact-set membership, action validity,
and edits from examples. It cannot generate predicates absent from input.
"""
import torch
from torch import nn
from torch.nn import functional as F
from twm_v2.model import TWM_JEPA_V2, NeuralFactMatcher, paired_features, MatchBatch


class CalibratedMatcher(NeuralFactMatcher):
    def __init__(self, hidden=64):
        super().__init__(hidden)
        # positive coefficients via softplus; learned from counterfactual examples
        self.pred_mismatch = nn.Parameter(torch.tensor(0.0))
        self.arity_mismatch = nn.Parameter(torch.tensor(0.0))
        self.argument_mismatch = nn.Parameter(torch.tensor(0.0))

    def forward(self, queries, facts, entities):
        device = self.net[0].weight.device
        if not queries:
            e = torch.empty(0, device=device)
            return MatchBatch(e, e, e)
        if not facts:
            e = torch.empty(0, device=device)
            return MatchBatch(torch.zeros(len(queries), device=device), e, e)
        pairs = [(q, fact) for q in queries for fact in facts]
        f = torch.tensor([paired_features(a, b, entities) for a, b in pairs],
                         dtype=torch.float32, device=device)
        logits = self.net(f).flatten()
        # Respect arbitrary entity IDs: compare only identity of argument
        # references, not their spellings; value of each penalty is LEARNED.
        different_arg_count = (f[:, 2::3] - f[:, 3::3]).sum(dim=-1)
        logits = logits - (F.softplus(self.pred_mismatch) * (1-f[:,0]) +
                           F.softplus(self.arity_mismatch) * (1-f[:,1]) +
                           F.softplus(self.argument_mismatch) * different_arg_count)
        logits = logits.reshape(len(queries),len(facts))
        evidence = logits.sigmoid().amax(dim=1)
        targets = torch.tensor([float(a==b) for a,b in pairs],device=device)
        return MatchBatch(evidence,logits.flatten(),targets)


class TWM_JEPA_V22(TWM_JEPA_V2):
    def __init__(self,dim=64,layers=1,heads=4,ema=.995):
        super().__init__(dim=dim,layers=layers,heads=heads,ema=ema)
        self.transition.matcher = CalibratedMatcher(dim)


def restore_v2(v2_checkpoint, device='cpu'):
    """Warm-start all compatible parameters from v2 without changing v2 weights."""
    payload=torch.load(v2_checkpoint,map_location=device,weights_only=True)
    if payload.get('version')!='twm_v2_relational':
        raise ValueError('Expected v2 checkpoint')
    model=TWM_JEPA_V22(dim=payload['dim'],layers=payload['layers']).to(device)
    incompat=model.load_state_dict(payload['model'],strict=False)
    expected={'transition.matcher.pred_mismatch','transition.matcher.arity_mismatch',
              'transition.matcher.argument_mismatch'}
    if set(incompat.missing_keys)!=expected or incompat.unexpected_keys:
        raise RuntimeError(f'Unexpected checkpoint mismatch: {incompat}')
    return model
