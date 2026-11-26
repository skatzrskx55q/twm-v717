"""A shared condition encoder and joint latent for qualitative + quantitative edits."""
import torch
from torch import nn

class MixedRuleTransition(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        self.atom=nn.Sequential(nn.Linear(2,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.cond=nn.Sequential(nn.Linear(width*2+1,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.numeric=nn.Sequential(nn.Linear(10,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.joint=nn.Sequential(nn.Linear(width*2,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.heads=nn.ModuleList([nn.Linear(width,k) for k in (2,3,3,3)])
    def forward(self,conds,masks,numerics):
        z=self.atom(conds)
        active=masks.unsqueeze(-1)
        summed=(z*active).sum(dim=1)
        mx=z.masked_fill(active<.5,-1e4).max(dim=1).values
        context=self.cond(torch.cat((summed,mx,masks.sum(dim=1,keepdim=True)),dim=1))
        latent=self.joint(torch.cat((context,self.numeric(numerics)),dim=1))
        return tuple(h(latent) for h in self.heads)
    def predict(self,conds,masks,numerics):
        self.eval()
        with torch.no_grad():
            outs=self(conds,masks,numerics)
            return torch.stack([x.argmax(-1) for x in outs],dim=1).tolist()
