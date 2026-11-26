"""Neural subset-score residual trained from first errors of autonomous rollouts.

Only candidate feature extraction, differentiable subset scoring, and typed
serialization are performed at inference. No reference oracle, hidden legality
checks, rule priority arbiter, pruning, clipping, or corrective substitution.
"""
import torch
from torch import nn
from twm_v711.model import load as load_v711
from twm_v78.model import binary_masks

class FirstErrorRanker(nn.Module):
    def __init__(self,parent_path='checkpoints_v711/checkpoint_811.pt',width=32):
        super().__init__()
        self.parent_path=parent_path
        self.width=width
        self.backbone=load_v711(parent_path)
        for p in self.backbone.parameters():p.requires_grad_(False)
        self.backbone.eval()
        self.node=nn.Sequential(nn.Linear(15,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.state_subset=nn.Sequential(nn.Linear(19,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.readout=nn.Sequential(nn.Linear(width*4+11,width),nn.GELU(),nn.Linear(width,1))
        # Zero output preserves v7.11 predictions before any training.
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def train(self,mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def features(self,world):
        base,res,rel,loc=self.backbone.features(world)
        x,p,prior,loc2=self.backbone.parent.parent.parent.features(world)
        if tuple(loc)!=tuple(loc2):
            raise RuntimeError('Unaligned candidate locations')
        return base.detach(),res.detach(),rel.detach(),x.detach(),p.detach(),prior.detach(),loc

    def energies(self,base,res,rel,x,p,prior):
        with torch.no_grad(): scores=self.backbone.energies(base,res,rel)
        n=x.size(0)
        masks=binary_masks(n,x.device)
        h=self.node(torch.cat((x,prior[:,None]),dim=-1))
        selected=masks@h
        omitted=(1-masks)@h
        count=masks.sum(-1,keepdim=True)
        msel=selected/count.clamp(min=1)
        mom=omitted/(n-count).clamp(min=1)
        z=self.state_subset(torch.cat((res.mean(1),rel.mean(1)),dim=-1))
        extremes=self.state_subset(torch.cat((res.amax(1),rel.amax(1)),dim=-1))
        # The pair descriptors encode relational overlaps and priorities as
        # input observations, not authoritative decisions.
        pp=torch.einsum('ki,ijc,kj->kc',masks,p,masks)/(count.clamp(min=1)**2)
        pc=torch.einsum('ki,ijc,kj->kc',masks,p,1-masks)/(count.clamp(min=1)*(n-count).clamp(min=1))
        features=torch.cat((msel,mom,z,extremes,pp,pc,count/n),dim=1)
        residual=self.readout(features).flatten()
        return scores+residual

    def forward(self,world):
        base,res,rel,x,p,prior,loc=self.features(world)
        return self.energies(base,res,rel,x,p,prior),loc

    def selection(self,world):
        with torch.no_grad():
            scores,loc=self(world)
            mask=binary_masks(len(loc),scores.device)[int(scores.argmax())]
            return tuple(loc[i] for i in range(len(loc)) if mask[i]>.5)

def load(path):
    cfg=torch.load(path,map_location='cpu',weights_only=True)
    m=FirstErrorRanker(cfg['parent_path'],cfg['width'])
    m.load_state_dict(cfg['model'])
    m.eval()
    return m
