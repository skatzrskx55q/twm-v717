"""Subset counterfactual critic; no teacher, legality check or state correction.

The score of an entire declarative effect subset is adjusted by a learned
subset-level neural critic. No inference-time resource clamp, relation conflict
arbiter, reference transition, or teacher-labeled feature is used. The feature
pools are neural observations; they are not used to veto a candidate subset.
"""
import torch
from torch import nn
from twm_v715.model import load as load_parent
from twm_v78.model import binary_masks


class CounterfactualEffectCritic(nn.Module):
    def __init__(self, parent_path='checkpoints_v715/checkpoint_851.pt', width=40):
        super().__init__()
        self.parent_path=str(parent_path)
        self.width=int(width)
        self.parent=load_parent(self.parent_path)
        for p in self.parent.parameters():
            p.requires_grad_(False)
        self.parent.eval()
        self.entity=nn.Sequential(nn.Linear(7,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.relation=nn.Sequential(nn.Linear(12,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.candidate=nn.Sequential(nn.Linear(15,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.context=nn.Sequential(nn.Linear(width*8+3,width*2),nn.GELU(),nn.Linear(width*2,width),nn.GELU(),nn.Linear(width,1))
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def train(self,mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    @torch.no_grad()
    def features(self,world):
        # Subset state contexts and candidate priors from a frozen predecessor.
        base,res,rel,x,p,prior,loc=self.parent.features(world)
        parent_scores=self.parent.energies(base,res,rel,x,p,prior).detach()
        return parent_scores.detach(),res.detach(),rel.detach(),x.detach(),prior.detach(),loc

    def energies(self,base,res,rel,x,prior):
        n=x.shape[0]
        mask=binary_masks(n,x.device)
        h=self.candidate(torch.cat((x,prior[:,None]),dim=1))
        selected=mask@h
        other=(1-mask)@h
        count=mask.sum(dim=1,keepdim=True)
        selected=selected/count.clamp_min(1)
        other=other/(n-count).clamp_min(1)
        entity=self.entity(res)
        rels=self.relation(rel)
        e_mean=entity.mean(1);e_max=entity.amax(1);e_min=entity.amin(1)
        r_mean=rels.mean(1);r_max=rels.amax(1);r_min=rels.amin(1)
        base_normal=(base-base.mean())/(base.std(unbiased=False).detach().clamp_min(1))
        obs=torch.cat((selected,other,e_mean,e_max,e_min,r_mean,r_max,r_min,
                       count/n,base_normal[:,None],mask.mean(1,keepdim=True)),dim=1)
        return base+self.context(obs).flatten()

    def forward(self,world):
        base,res,rel,x,prior,loc=self.features(world)
        return self.energies(base,res,rel,x,prior),loc

    def selection(self,world):
        with torch.no_grad():
            scores,loc=self(world)
            mask=binary_masks(len(loc),scores.device)[int(scores.argmax())]
            return tuple(loc[i] for i in range(len(loc)) if mask[i]>.5)


def load(path):
    data=torch.load(path,map_location='cpu',weights_only=True)
    model=CounterfactualEffectCritic(data['parent_path'],data['width'])
    model.load_state_dict(data['model'])
    model.eval()
    return model
