"""Neural effect-dependency graph over raw typed proposal addresses.

Graph construction only indexes declared source/destination/fact identities and
numeric observations. It NEVER performs a legality test, resource arbitration,
relation-conflict veto, priority execution, teacher transition or state repair.
The neural head alone scores every complete subset. Typed effect application is
still inherited from the prior TWM research grammar, NOT learned arithmetic.
"""
import torch
from torch import nn
from twm_v711.model import load as load_v711
from twm_v75.world import enumerate_bindings
from twm_v76.world import single_cases
from twm_v78.model import binary_masks


def structural_observations(world, locations):
    """12 raw attributes per candidate, 12 symmetric relation attributes per pair.

    Index equality is observation, not a decision about compatibility. The
    model can assign either sign to the learned influence of each observation.
    """
    state=world.state
    index={key:i for i,key in enumerate(state.entities)}
    cases=single_cases(world)
    meta=[];nodes=[]
    for j,k in locations:
        c=cases[j]
        u,v,_=list(enumerate_bindings(c))[k]
        law=c.law
        i=index[u];l=index[v];priority=float(world.proposals[j].priority)
        is_debit=float(law.mode in ('consume','transfer'))
        is_credit=float(law.mode in ('produce','transfer'))
        exists=float((law.effect_predicate,u,v) in state.facts)
        nodes.append([float(state.stocks[i])/16,float(state.capacities[i])/16,
                      float(state.stocks[l])/16,float(state.capacities[l])/16,
                      float(law.amount)/10,is_debit,is_credit,
                      float(law.relation_add),exists,priority/20,
                      float(law.mode=='transfer'),float(law.mode=='produce')])
        meta.append((u,v,law.effect_predicate,bool(law.relation_add),
                     law.amount,priority,law.mode))
    n=len(meta);edges=torch.zeros(n,n,12)
    for i in range(n):
        u,v,p,a,amount,priority,mode=meta[i]
        for j in range(i+1,n):
            uu,vv,pp,aa,am,pr,m=meta[j]
            same_fact=float((p,u,v)==(pp,uu,vv))
            # Symmetric syntactic descriptors: no physical validity verdict.
            desc=[float(u==uu),float(v==vv),float(u==vv),float(v==uu),
                  same_fact,float(p==pp),float(a==aa),float(a!=aa),
                  float(u in (uu,vv) or v in (uu,vv)),
                  abs(priority-pr)/20,abs(amount-am)/10,
                  float(mode==m)]
            edges[i,j]=torch.tensor(desc);edges[j,i]=torch.tensor(desc)
    return torch.tensor(nodes,dtype=torch.float32),edges


class EffectDependencyEnergy(nn.Module):
    def __init__(self,parent_path='checkpoints_v711/checkpoint_811.pt',width=32,use_edges=True):
        super().__init__()
        self.parent_path=str(parent_path);self.width=int(width);self.use_edges=bool(use_edges)
        self.parent=load_v711(self.parent_path)
        for p in self.parent.parameters():p.requires_grad_(False)
        self.parent.eval()
        self.node=nn.Sequential(nn.Linear(12,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.edge=nn.Sequential(nn.Linear(width*2+12,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        self.message=nn.Sequential(nn.Linear(width*2,width),nn.GELU(),nn.Linear(width,width))
        self.readout=nn.Sequential(nn.Linear(width*5+5,width*2),nn.GELU(),
                                   nn.Linear(width*2,width),nn.GELU(),nn.Linear(width,1))
        nn.init.zeros_(self.readout[-1].weight);nn.init.zeros_(self.readout[-1].bias)

    def train(self,mode=True):
        super().train(mode);self.parent.eval();return self

    @torch.no_grad()
    def features(self,world):
        base,_,_,loc=self.parent.features(world)
        nodes,edges=structural_observations(world,loc)
        return base.detach(),nodes,edges,loc

    def energies(self,base,nodes,edges):
        n=len(nodes);masks=binary_masks(n,base.device)
        h=self.node(nodes)
        if self.use_edges:
            hi=h[:,None,:].expand(n,n,-1);hj=h[None,:,:].expand(n,n,-1)
            desc=torch.cat((hi+hj,torch.abs(hi-hj),edges),-1)
            e=self.edge(desc)
            valid=(1-torch.eye(n,device=base.device))[:,:,None]
            e=e*valid
            messages=e.sum(1)/max(1,n-1)
            h=h+self.message(torch.cat((h,messages),-1))
        else:
            # Controlled ablation: node observations retained, all relational
            # edges and graph messages disabled, no conflict logic added.
            e=torch.zeros(n,n,self.width,device=base.device)
        count=masks.sum(-1,keepdim=True)
        picked=masks@h/count.clamp_min(1)
        omitted=(1-masks)@h/(n-count).clamp_min(1)
        ss=torch.einsum('bi,ijc,bj->bc',masks,e,masks)
        so=torch.einsum('bi,ijc,bj->bc',masks,e,1-masks)
        oo=torch.einsum('bi,ijc,bj->bc',1-masks,e,1-masks)
        ss=ss/(count.clamp_min(1)**2)
        so=so/(count.clamp_min(1)*(n-count).clamp_min(1))
        oo=oo/((n-count).clamp_min(1)**2)
        desc=torch.cat((picked,omitted,ss,so,oo,
                        count/n,count/8,base[:,None],
                        (base-base.mean())[:,None]/base.std(unbiased=False).clamp_min(1),
                        torch.ones_like(count)),dim=1)
        return base+self.readout(desc).flatten()

    def forward(self,world):
        base,nodes,edges,loc=self.features(world)
        return self.energies(base,nodes,edges),loc

    def selection(self,world):
        with torch.no_grad():
            scores,loc=self(world)
            chosen=binary_masks(len(loc),scores.device)[int(scores.argmax().item())]
            return tuple(loc[i] for i in range(len(loc)) if chosen[i]>.5)


def load(path):
    cfg=torch.load(path,map_location='cpu',weights_only=True)
    model=EffectDependencyEnergy(cfg['parent_path'],cfg['width'],cfg['use_edges'])
    model.load_state_dict(cfg['model']);model.eval();return model
