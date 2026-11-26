"""Shared graph-level node encoder and learned per-edge transition scorer.

The input adapter does NOT create pair-specific clause truth tables or enumerate
candidate tuples. Pair coordinates are created by the *network*, because the
output itself is an adjacency matrix of possible edits. Typed role alignment is
fixed syntax grounding, not a semantic execution rule. Conjunction and resource
feasibility remain neural; the final decoder never enforces them.
"""
import torch
from torch import nn
from twm_v72.model import CandidateEditor

class ObjectGraphEditor(nn.Module):
    def __init__(self,width=80,context_width=32):
        super().__init__()
        self.width=width;self.context_width=context_width
        # Base is the previous neural mechanism, now operating inside the graph model.
        self.base=CandidateEditor(width)
        self.node_embed=nn.Sequential(nn.Linear(3,context_width),nn.GELU(),nn.Linear(context_width,context_width),nn.GELU())
        self.messages=nn.Sequential(nn.Linear(3*context_width,context_width),nn.GELU(),nn.Linear(context_width,context_width),nn.GELU())
        self.edge_latent=nn.Sequential(nn.Linear(3*context_width,context_width),nn.GELU(),nn.Linear(context_width,context_width),nn.GELU())
        self.correction=nn.ModuleList(nn.Linear(context_width,k) for k in (2,3,3,3))
        # Zero initialization guarantees exact parity with prior checkpoint at t=0.
        for head in self.correction:
            nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
        self.residual_scale=0.5

    def graph_features(self,g):
        x,A,cl,mask,eff,r=g.nodes,g.relations,g.clauses,g.clause_mask,g.effect_edges,g.rule
        n=x.shape[0]-1
        pos=torch.arange(1,n+1,device=x.device)
        U=pos[:,None].expand(n,n);V=pos[None,:].expand(n,n)
        role_nodes=torch.stack((torch.zeros_like(U),U,V),dim=0)
        cond=[]
        for k in range(4):
            # Role selectors are *law syntax*. Facts remain unbound until here.
            left=int(cl[k,0].item());right=int(cl[k,1].item())
            hit=A[k][role_nodes[left],role_nodes[right]]
            cond.append(torch.stack((hit,torch.full_like(hit,cl[k,2])),dim=-1))
        cond=torch.stack(cond,dim=2)
        # Fixed typed law slots, matching historical benchmark for clean ablation.
        amt=r[0].expand(n,n)
        mode=r[1:4].expand(n,n,3)
        add=r[4].expand(n,n);reverse=r[5].expand(n,n)
        effect=torch.where(reverse>.5,eff[V,U],eff[U,V])
        numeric=torch.cat((x[U,0,None],x[V,0,None],x[U,1,None],x[V,1,None],amt[...,None],mode,add[...,None],reverse[...,None],effect[...,None]),-1)
        assert numeric.shape[-1]==11
        return cond,mask.expand(n,n,4),numeric

    def object_context(self,g):
        h=self.node_embed(g.nodes)
        # Message passing over input fact graph, before querying any effect pair.
        A=g.relations*g.clause_mask[:,None,None]
        edges=A.amax(dim=0)
        inbound=edges.transpose(0,1)@h / edges.transpose(0,1).sum(-1,keepdim=True).clamp(min=1)
        outbound=edges@h / edges.sum(-1,keepdim=True).clamp(min=1)
        h=self.messages(torch.cat((h,inbound,outbound),dim=-1))
        return h[1:]

    def forward_graph(self,g):
        clause,mask,numeric=self.graph_features(g)
        n=clause.shape[0]
        base=self.base(clause.view(n*n,4,2),mask.reshape(n*n,4),numeric.reshape(n*n,11))
        h=self.object_context(g)
        U=h[:,None,:].expand(n,n,-1);V=h[None,:,:].expand(n,n,-1)
        latent=self.edge_latent(torch.cat((U,V,(U-V).abs()),dim=-1))
        correction=[head(latent).reshape(n*n,-1)*self.residual_scale for head in self.correction]
        return tuple((x+y).reshape(n,n,-1) for x,y in zip(base,correction))

    def predict_graph(self,g):
        self.eval()
        with torch.no_grad():
            return torch.stack([z.argmax(-1) for z in self.forward_graph(g)],dim=-1)

    def load_base(self,checkpoint):
        self.base.load_state_dict(checkpoint.state_dict())
        return self
