"""One torch.Module for differentiable entity binding and fact-level edit choice.

No deterministic condition evaluation, effect instantiation, or rule engine is
implemented here. Pretrained v5.4 pointer forms a trainable subnetwork.
"""
import torch
from torch import nn
from torch.nn import functional as F
from twm_v54.model import RelationalPointer
from twm_v54.inference import collate as pointer_collate

class JointTransition(nn.Module):
    def __init__(self,dim=48):
        super().__init__()
        self.dim=dim
        self.pointer=RelationalPointer(dim)
        self.edit_match=nn.Sequential(nn.Linear(12,dim),nn.GELU(),
                                      nn.Linear(dim,dim),nn.GELU())
        self.decoder=nn.Sequential(nn.Linear(dim+3,dim),nn.GELU(),
                                   nn.Linear(dim,dim),nn.GELU(),nn.Linear(dim,3))

    def forward(self,query,device='cpu'):
        ptr=self.pointer(*pointer_collate([query.pointer],device))[0]
        tgt=query.target_indices.to(device)
        p=ptr[tgt]
        matcher=self.edit_match(query.structural.to(device))  # [P,E,D]
        presence=query.present.to(device)
        stats=torch.cat((torch.sigmoid(p).unsqueeze(-1),
                         torch.tanh(p/8).unsqueeze(-1),presence),dim=-1)
        stats=stats[:,None,:].expand(-1,query.effects,-1)
        # Score EACH template independently. Early feature-wise max pooling
        # leaks the ADD flag of one template into the matches of a REMOVE
        # template that happens to share a predicate.
        return self.decoder(torch.cat((matcher,stats),dim=-1))

    def loss(self,query,labels,pos_weight=15.):
        y=self(query).float()
        return F.cross_entropy(y,labels,weight=y.new_tensor([1.,pos_weight,pos_weight]))
