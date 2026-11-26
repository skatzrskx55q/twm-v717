"""Differentiable clause-to-graph grounding learned from scratch.

Input is a graph plus *syntax* of clauses; the network learns an attention
mapping from the syntactic roles actor/u/v to graph node positions.  Neither
clause satisfaction nor numerical legality is supplied to the scorer as a
precomputed feature. The decoder remains the unchanged v7.3 decoder, with no
corrective clamps and no oracle.  Pairwise NxN outputs remain a limitation.
"""
import torch
from torch import nn
from torch.nn import functional as F

class LearnedGroundingEditor(nn.Module):
    def __init__(self,width=96,role_temperature=.32):
        super().__init__()
        self.width=width
        self.role_temperature=float(role_temperature)
        # A learnable syntax-to-role mapping, not a programmatic read of the
        # requested clause's truth. Input is the one-hot role ID in the law.
        self.role_selector=nn.Linear(3,3,bias=False)
        nn.init.normal_(self.role_selector.weight,mean=0,std=.12)
        self.literal=nn.Sequential(nn.Linear(2,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.combine=nn.Sequential(nn.Linear(width*2+1,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.resources=nn.Sequential(nn.Linear(11,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.fuse=nn.Sequential(nn.Linear(width*2,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.heads=nn.ModuleList([nn.Linear(width,k) for k in (2,3,3,3)])

    def pair_features(self,g):
        x,A,cl,mask,eff,r=g.nodes,g.relations,g.clauses,g.clause_mask,g.effect_edges,g.rule
        n=x.shape[0]-1
        pos=torch.arange(1,n+1,device=x.device)
        U=pos[:,None].expand(n,n);V=pos[None,:].expand(n,n)
        role_nodes=torch.stack((torch.zeros_like(U),U,V),0)
        # One-hot for roles: the selector is learned, and produces a convex
        # mixture of actor/u/v node pointers for each syntax role.
        syntax=F.one_hot(cl[:,:2].long(),num_classes=3).to(x.dtype)
        role_weights=F.softmax(self.role_selector(syntax)/self.role_temperature,dim=-1)
        # Each clause: differentiable attention over raw relation matrix.
        # It does NOT calculate (present == required) or AND in Python.
        membership=[]
        for k in range(4):
            relation=A[k]
            # Soft role grounding: weighted edges across the nine role pairs.
            choices=[]
            for a in range(3):
                for b in range(3):
                    choices.append(relation[role_nodes[a],role_nodes[b]])
            vals=torch.stack(choices,-1).reshape(n,n,3,3)
            hit=torch.einsum('ijab,a,b->ij',vals,role_weights[k,0],role_weights[k,1])
            membership.append(hit)
        memberships=torch.stack(membership,-1)
        clauses=torch.stack((memberships,cl[:,2].expand(n,n,4)),dim=-1)
        modes=r[1:4].expand(n,n,3)
        event=torch.where(r[5]>.5,eff[V,U],eff[U,V])
        numeric=torch.cat((x[U,0,None],x[V,0,None],x[U,1,None],x[V,1,None],
                           r[0].expand(n,n,1),modes,r[4].expand(n,n,1),
                           r[5].expand(n,n,1),event[...,None]),-1)
        return clauses,mask.expand(n,n,4),numeric,memberships

    def forward_graph(self,g,return_literals=False):
        clauses,mask,numeric,membership=self.pair_features(g)
        n=clauses.shape[0]
        clauses=clauses.reshape(n*n,4,2);masks=mask.reshape(n*n,4)
        z=self.literal(clauses)
        w=masks.unsqueeze(-1)
        summed=(z*w).sum(-2)
        maxed=z.masked_fill(w<.5,-1e4).max(-2).values
        c=self.combine(torch.cat((summed,maxed,masks.sum(-1,keepdim=True)),dim=-1))
        fused=self.fuse(torch.cat((c,self.resources(numeric.reshape(n*n,11))),dim=-1))
        heads=tuple(h(fused).reshape(n,n,-1) for h in self.heads)
        return (heads,membership) if return_literals else heads

    def predict_graph(self,g):
        self.eval()
        with torch.no_grad():
            return torch.stack([h.argmax(-1) for h in self.forward_graph(g)],dim=-1)

class CoupledGroundingEditor(LearnedGroundingEditor):
    """Ablation: couple neural edit logits to the network's neural event score.

    This is differentiable *inside the network*. No symbolic conditions,
    numerical legality checks or posthoc corrections are introduced.
    """
    def __init__(self,width=96,role_temperature=.18,coupling=.7):
        super().__init__(width,role_temperature)
        self.coupling=float(coupling)

    def forward_graph(self,g,return_literals=False):
        heads,membership=super().forward_graph(g,return_literals=True)
        event_evidence=(heads[0][...,1:2]-heads[0][...,0:1])*self.coupling
        coupled=(heads[0],)+tuple(torch.cat((x[...,:1],x[...,1:]+event_evidence),-1) for x in heads[1:])
        return (coupled,membership) if return_literals else coupled
