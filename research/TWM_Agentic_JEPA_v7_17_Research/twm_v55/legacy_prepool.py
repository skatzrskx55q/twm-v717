"""Reproduction adapter for an abandoned v5.5 pilot (NOT final inference).

The 150/450-step negative checkpoints used early feature-wise pooling across
ADD/REMOVE templates. Saved here solely to replay its failure mode. The final
runtime and model import neither this adapter nor the teacher.
"""
import torch
from torch import nn
from twm_v54.model import RelationalPointer
from twm_v54.inference import collate as pointer_collate
from .inference import build_query

class PrePoolJoint(nn.Module):
    def __init__(self,dim=48):
        super().__init__()
        self.dim=dim
        self.pointer=RelationalPointer(dim)
        self.edit_match=nn.Sequential(nn.Linear(12,dim),nn.GELU(),
                                      nn.Linear(dim,dim),nn.GELU())
        self.decoder=nn.Sequential(nn.Linear(dim+3,dim),nn.GELU(),
                                   nn.Linear(dim,dim),nn.GELU(),nn.Linear(dim,3))

    def forward(self,query):
        ptr=self.pointer(*pointer_collate([query.pointer]))[0]
        p=ptr[query.target_indices]
        pooled=self.edit_match(query.structural).max(dim=1).values
        stats=torch.cat([p.sigmoid()[:,None],torch.tanh(p/8)[:,None],query.present],dim=-1)
        return self.decoder(torch.cat([pooled,stats],-1))

@torch.no_grad()
def predict_prepool(model,world,action,confidence=.5):
    q=build_query(world,action)
    probs=model(q).softmax(-1)
    best=torch.zeros((len(q.atoms),2))
    for r,i in enumerate(q.atom_indices.tolist()):
        best[i]=torch.maximum(best[i],probs[r,1:])
    facts=set(world.facts)
    for i,atom in enumerate(q.atoms):
        probability,operation=best[i].max(dim=0)
        if probability.item()>=confidence:
            if operation.item()==0:facts.add(atom)
            else:facts.discard(atom)
    return world.with_facts(facts)
