"""Teacher-free neural multi-effect scorer, initialized from v7.11.

All legal/illegal subset scores are learned. Neither feature construction nor
selection calls reference semantics. No post-hoc resource or relation repair.
"""
import torch
from torch import nn
from twm_v711.model import load as load_v711

class ScheduleRobustEnergy(nn.Module):
    def __init__(self,parent_path='checkpoints_v711/checkpoint_811.pt',width=48):
        super().__init__()
        self.parent_path=parent_path
        self.backbone=load_v711(parent_path)
        # Frozen v7.10 scorer; fine tune the v7.11 neural residual only.
        self.backbone.parent.eval()
        for p in self.backbone.parent.parameters():p.requires_grad_(False)
        self.width=width
        # A separate residual can learn order-robust distinctions without
        # overwriting the pretrained v7.11 score surface completely.
        self.extra=nn.Sequential(nn.Linear(7+12+2,width),nn.GELU(),
                                 nn.Linear(width,width),nn.GELU(),nn.Linear(width,1))
        nn.init.normal_(self.extra[-1].weight,std=.0005)
        nn.init.zeros_(self.extra[-1].bias)
        self.scale=nn.Parameter(torch.tensor(.20))

    def train(self,mode=True):
        super().train(mode);self.backbone.parent.eval();return self

    def features(self,world):return self.backbone.features(world)

    def energies(self,base,res,rel):
        prev=self.backbone.energies(base,res,rel)
        features=torch.cat((res.mean(1),rel.mean(1),
            res[:,:,4].mean(1,keepdim=True),rel[:,:,11].sum(1,keepdim=True)),dim=-1)
        return prev+self.scale*self.extra(features).flatten()

    def forward(self,world):
        a,r,l,loc=self.features(world)
        return self.energies(a,r,l),loc

    def selection(self,world):
        from twm_v78.model import binary_masks
        with torch.no_grad():
            scores,loc=self(world)
            mask=binary_masks(len(loc),scores.device)[scores.argmax()]
            return tuple(loc[j] for j in range(len(loc)) if mask[j]>.5)


def load(path):
    cfg=torch.load(path,map_location='cpu',weights_only=True)
    m=ScheduleRobustEnergy(cfg['parent_path'],cfg['width']);m.load_state_dict(cfg['model']);m.eval()
    return m
