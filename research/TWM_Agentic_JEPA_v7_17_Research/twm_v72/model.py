"""One parameter-shared relation/number editor over all candidate bindings."""
import torch
from torch import nn

class CandidateEditor(nn.Module):
    def __init__(self,width=80):
        super().__init__()
        self.literal=nn.Sequential(nn.Linear(2,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.combine=nn.Sequential(nn.Linear(width*2+1,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.resources=nn.Sequential(nn.Linear(11,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.fusion=nn.Sequential(nn.Linear(width*2,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.heads=nn.ModuleList(nn.Linear(width,k) for k in (2,3,3,3))
    def forward(self,clauses,masks,extra):
        z=self.literal(clauses); a=masks.unsqueeze(-1)
        summed=(z*a).sum(-2)
        maxed=z.masked_fill(a<.5,-1e4).max(-2).values
        context=self.combine(torch.cat((summed,maxed,masks.sum(-1,keepdim=True)),dim=-1))
        fused=self.fusion(torch.cat((context,self.resources(extra)),dim=-1))
        return tuple(h(fused) for h in self.heads)
    def predict(self,clauses,masks,extra):
        self.eval()
        with torch.no_grad():
            return torch.stack([h.argmax(-1) for h in self(clauses,masks,extra)],dim=-1).tolist()
