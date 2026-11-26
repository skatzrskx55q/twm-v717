"""Neural arbitration over simultaneous proposals.

A frozen pretrained compositional rule network gives neural estimates of
predicate satisfaction and numeric legality. The newly trained neural head
scores candidate proposals JOINTLY via softmax (including a learned no-op).
The Python decoder only applies the SELECTED typed edit; it never checks if
that edit was allowed. No oracle is accessed by this module.
"""
import torch
from torch import nn
from torch.nn import functional as F
from twm_v75.world import encode
from twm_v75.model import CompositionalRuleModel
from .world import single_cases

class ConflictArbitrator(nn.Module):
    def __init__(self,base=None,width=40):
        super().__init__()
        self.base=base if base is not None else CompositionalRuleModel()
        for v in self.base.parameters():v.requires_grad_(False)
        self.base.eval()
        self.validity=nn.Sequential(nn.Linear(11,width),nn.GELU(),nn.Linear(width,width),nn.GELU(),nn.Linear(width,1))
        self.priority=nn.Sequential(nn.Linear(1,12),nn.Tanh(),nn.Linear(12,1))
        self.null_score=nn.Parameter(torch.tensor(0.0))
        self.law_bias=nn.Parameter(torch.tensor(0.0))

    def train(self,mode=True):
        super().train(mode)
        self.base.eval()
        return self

    @torch.no_grad()
    def features(self,m):
        items=[];locations=[]
        for i,c in enumerate(single_cases(m)):
            raw,num,bindings=encode(c)
            yes,logic,legal=self.base.forward_components(raw,num,c.law.expr)
            # The first ten dims concern an individual candidate. No
            # truth/legality/reference labels are used at inference.
            f=torch.cat([yes,logic,legal,num],dim=1)
            items.append(f)
            locations.extend((i,k) for k in range(len(bindings)))
        x=torch.cat(items)
        pri=torch.tensor([[float(m.proposals[i].priority)] for i,_ in locations])
        return x,pri,locations

    def logits(self,features,priorities):
        # positive score should dominate no-op; priority orders valid options.
        validity=self.validity(features).flatten()
        pr=self.priority(priorities).flatten()
        candidate=validity+pr+self.law_bias
        no_op=self.null_score.view(1)
        return torch.cat((candidate,no_op)),validity

    def forward(self,m):
        x,p,locations=self.features(m)
        logits,validity=self.logits(x,p)
        return logits,validity,locations

class PriorityLinearArbitrator(ConflictArbitrator):
    """Ablation: a learned unsaturated affine priority representation."""
    def __init__(self,base=None,width=40):
        super().__init__(base,width)
        self.priority=nn.Linear(1,1,bias=False)
        with torch.no_grad():self.priority.weight.fill_(1.0)
