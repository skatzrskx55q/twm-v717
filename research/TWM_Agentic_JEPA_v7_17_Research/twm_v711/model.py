"""Learned subset scorer for changing-world histories; teacher-free inference.

A frozen v7.10 whole-subset scorer is augmented with a trainable residual.
No legality filtering, oracle calls, priority arbitration or posthoc correction.
"""
import torch
from torch import nn
from twm_v710.load import load as load_v710

class DenseTrajectoryEnergy(nn.Module):
    def __init__(self,parent_path='checkpoints_v710/checkpoint_801.pt',width=48):
        super().__init__()
        self.parent_path=parent_path
        self.parent=load_v710(parent_path)
        for param in self.parent.parameters():param.requires_grad_(False)
        self.parent.eval()
        self.width=width
        self.resource_layer=nn.Sequential(nn.Linear(7,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.relation_layer=nn.Sequential(nn.Linear(12,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.readout=nn.Sequential(nn.Linear(width*6+2,width),nn.GELU(),nn.Linear(width,width),nn.GELU(),nn.Linear(width,1))
        nn.init.normal_(self.readout[-1].weight,std=.002)
        nn.init.zeros_(self.readout[-1].bias)

    def train(self,mode=True):
        super().train(mode);self.parent.eval();return self

    @torch.no_grad()
    def features(self,world):
        x,p,pri,res,rel,loc=self.parent.features(world)
        energies=self.parent.energies(x,p,pri,res,rel).detach()
        # no reference labels used here; subset context from parent features.
        return energies,res,rel,loc

    def energies(self,base,res,rel):
        a=self.resource_layer(res)
        b=self.relation_layer(rel)
        dim=res.shape[0]
        # Empty groups are explicitly represented to keep the scorer valid.
        features=torch.cat((a.mean(1),a.amax(1),a.amin(1),
                            b.mean(1),b.amax(1),b.amin(1),
                            res[:,:,4].mean(1,keepdim=True),rel[:,:,11].sum(1,keepdim=True)),dim=-1)
        assert features.shape[0]==dim
        return base+self.readout(features).flatten()

    def forward(self,world):
        base,res,rel,loc=self.features(world)
        return self.energies(base,res,rel),loc

    def selection(self,world):
        from twm_v78.model import binary_masks
        with torch.no_grad():
            scores,loc=self(world)
            mask=binary_masks(len(loc),scores.device)[scores.argmax()]
            return tuple(loc[j] for j in range(len(loc)) if mask[j]>.5)


def load(path):
    cfg=torch.load(path,map_location='cpu',weights_only=True)
    model=DenseTrajectoryEnergy(cfg['parent_path'],cfg['width'])
    model.load_state_dict(cfg['model']);model.eval()
    return model
