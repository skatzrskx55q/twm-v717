"""Graph-conditioned learned energy over joint candidate-law subsets.

Neural inference only. Relation/resource candidate descriptors are supplied by
frozen predecessors; ALL consistency/legality decisions remain learned. No
reference oracle is imported, and no invalid-state correction is performed.

Pairwise proposal messages are order-equivariant (shared embeddings, summed
messages); a neural readout scores selected and omitted proposal embeddings.
The same model supports 1..8 candidate effects and exhaustive subset search.
"""
import torch
from torch import nn
from twm_v711.model import load as load_parent
from twm_v78.model import binary_masks

class LawInteractionEnergy(nn.Module):
    def __init__(self,parent_path='checkpoints_v711/checkpoint_811.pt',width=48,graph=True):
        super().__init__()
        self.parent_path=parent_path
        self.backbone=load_parent(parent_path)
        for p in self.backbone.parameters():p.requires_grad_(False)
        self.backbone.eval()
        self.width=width
        self.graph=bool(graph)
        self.node=nn.Sequential(nn.Linear(15,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.edge=nn.Sequential(nn.Linear(width*2+5,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.readout=nn.Sequential(nn.Linear(width*4+3,width),nn.GELU(),nn.Linear(width,width),nn.GELU(),nn.Linear(width,1))
        nn.init.normal_(self.readout[-1].weight,std=.0005)
        nn.init.zeros_(self.readout[-1].bias)
        self.scale=nn.Parameter(torch.tensor(.50))

    def train(self,mode=True):
        super().train(mode);self.backbone.eval();return self

    @torch.no_grad()
    def features(self,world):
        base,res,rel,loc=self.backbone.features(world)
        x,p,prior,candidates=self.backbone.parent.parent.parent.features(world)
        if tuple(loc)!=tuple(candidates):raise RuntimeError('Candidate bindings do not match')
        return base.detach(),res.detach(),rel.detach(),x.detach(),p.detach(),prior.detach(),loc

    def energies(self,base,res,rel,x,p,prior):
        with torch.no_grad():start=self.backbone.energies(base,res,rel)
        n=len(x); masks=binary_masks(n,x.device)   # [2^n,n]
        h=self.node(torch.cat((x,prior[:,None]),dim=-1))
        # Dense interactions of rule embeddings with the frozen predecessor's
        # raw pair descriptor. No Python rule precedence, conflict check, or
        # legality test is performed anywhere in this module.
        lhs=h[:,None,:].expand(n,n,-1)
        rhs=h[None,:,:].expand(n,n,-1)
        e=self.edge(torch.cat((lhs,rhs,p),dim=-1))
        if not self.graph:e=torch.zeros_like(e)  # matched no-message ablation
        nonself=(1-torch.eye(n,device=x.device))
        e=e*nonself[:,:,None]
        # Selected-to-selected and selected-to-omitted neural messages,
        # both conditioned on the entire chosen subset (not only its size).
        message=torch.einsum('ki,ijh,kj->kh',masks,e,masks)
        cross=torch.einsum('ki,ijh,kj->kh',masks,e,1-masks)
        selected=masks@h
        omitted=(1-masks)@h
        denom=masks.sum(-1,keepdim=True).clamp(min=1.)
        omitted_denom=(n-masks.sum(-1,keepdim=True)).clamp(min=1.)
        desc=torch.cat((selected/denom,omitted/omitted_denom,
                       message/(denom**2),cross/(denom*omitted_denom),
                       masks.sum(-1,keepdim=True)/n,
                       masks.sum(-1,keepdim=True)/8.,
                       (masks.sum(-1,keepdim=True)>0).float()),dim=-1)
        return start+self.scale*self.readout(desc).flatten()

    def forward(self,world):
        a,r,l,x,p,prior,loc=self.features(world)
        return self.energies(a,r,l,x,p,prior),loc

    def selection(self,world):
        with torch.no_grad():
            scores,loc=self(world)
            mask=binary_masks(len(loc),scores.device)[int(scores.argmax())]
            return tuple(loc[j] for j in range(len(loc)) if mask[j]>.5)

def load(path):
    cfg=torch.load(path,map_location='cpu',weights_only=True)
    m=LawInteractionEnergy(cfg['parent_path'],cfg['width'],cfg['graph'])
    m.load_state_dict(cfg['model']);m.eval();return m
