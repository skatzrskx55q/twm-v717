"""Experimental 1-hop graph-aware neural entity pointer for demonstration edits.

Unlike action-slot-only v2.3, the pointer's vocabulary is the entire target
entity set. A neural scorer ranks objects using identity and comparable 1-hop
relations anchored on action arguments. Schema names are opaque; no oracle or
fixed semantic rules are consulted. Still a narrow, example-based transducer.
"""
import torch
from torch import nn
from torch.nn import functional as F
from twm.schema import Atom
from .model import TWM_V23, changes, edit_features, FEATURE_SIZE, MAX_ARGS
from .types import Demonstration


def profile(e,world,action):
    """Pure syntax representation; no world-state transitions or effects."""
    roles=tuple(int(e==a) for a in action.args)
    paths=set()
    # k: action argument anchor. p,i,j: relation name & positions.
    for fact in world.facts:
        for i,arg in enumerate(fact.args):
            if arg!=e:continue
            for j,other in enumerate(fact.args):
                if i==j:continue
                for k,role in enumerate(action.args):
                    if other==role:
                        paths.add((fact.pred,len(fact.args),i,j,k))
    return roles,paths


def pair_features(src, dst, demo, target, action):
    s_roles,s_paths=profile(src,demo.before,demo.action)
    t_roles,t_paths=profile(dst,target,action)
    # Exact name and role-index equality of two observed *relations* is a
    # structural feature, NOT a hard constraint determining the answer.
    matching=s_paths & t_paths
    aligned_roles=[float(k<len(s_roles) and k<len(t_roles) and s_roles[k] and t_roles[k]) for k in range(MAX_ARGS)]
    src_bits=[float(k<len(s_roles) and s_roles[k]) for k in range(MAX_ARGS)]
    dst_bits=[float(k<len(t_roles) and t_roles[k]) for k in range(MAX_ARGS)]
    path_bits=[float(any(row[-1]==k for row in matching)) for k in range(MAX_ARGS)]
    source_type=demo.before.entities.get(src)
    target_type=target.entities.get(dst)
    return (aligned_roles+src_bits+dst_bits+path_bits +
            [float(bool(matching)),min(len(matching),3)/3,
             float(bool(s_paths)),float(bool(t_paths)),
             float(source_type==target_type)])


class GraphDecoder(nn.Module):
    def __init__(self,dim=48):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(FEATURE_SIZE+2,dim),nn.GELU(),nn.Linear(dim,dim),nn.GELU())
        self.gate=nn.Linear(dim,1)
        self.op=nn.Linear(dim,2)
        self.pointer=nn.Sequential(nn.Linear(dim+21,dim),nn.GELU(),nn.Linear(dim,1))

    def forward(self,demo,target,action):
        observed=changes(demo)
        device=self.gate.weight.device
        if not observed:
            return {'observed':[], 'gate':torch.empty((0,),device=device),
                    'ops':torch.empty((0,2),device=device),'ptr':[],
                    'entities':tuple(sorted(target.entities))}
        entity_ids=tuple(sorted(target.entities))
        all_x=[]
        for atom,sign in observed:
            src_path=sum(bool(profile(a,demo.before,demo.action)[1]) for a in atom.args)
            src_direct=sum(a in demo.action.args for a in atom.args)
            all_x.append(edit_features(atom,sign,demo.action)+[
                src_path/max(1,len(atom.args)),src_direct/max(1,len(atom.args))])
        h=self.encoder(torch.tensor(all_x,dtype=torch.float32,device=device))
        ptr=[]
        for i,(atom,sign) in enumerate(observed):
            row=[]
            for arg in atom.args:
                features=torch.tensor([pair_features(arg,ent,demo,target,action)
                                       for ent in entity_ids],dtype=torch.float32,device=device)
                assert features.shape[1]==21
                row.append(self.pointer(torch.cat([h[i:i+1].expand(len(entity_ids),-1),
                                                   features],dim=-1)).flatten())
            ptr.append(row)
        return {'observed':observed,'gate':self.gate(h).squeeze(-1),
                'ops':self.op(h),'ptr':ptr,'entities':entity_ids}


class GraphTWM_V23(TWM_V23):
    def __init__(self,dim=48,valid_checkpoint=None):
        super().__init__(dim,valid_checkpoint)
        self.graph=GraphDecoder(dim)
        for p in self.effect_decoder.parameters():p.requires_grad_(False)

    def forward(self,demo,target,action):
        # super calculates validity with a pretrained neural matcher but never
        # proposes edits using a list of target candidates.
        outer=super().forward(demo,target,action)
        out=self.graph(demo,target,action)
        out['validity']=outer['validity']
        return out

    @torch.no_grad()
    def predict(self,demo,target,action,valid_threshold=.5,edit_threshold=.5):
        self.eval();out=self(demo,target,action)
        vp=float(out['validity'].sigmoid())
        if vp<valid_threshold:return target.copy(),False,vp
        facts=set(target.facts)
        for i,(src,_) in enumerate(out['observed']):
            if float(out['gate'][i].sigmoid())<edit_threshold:continue
            args=[]
            for row in out['ptr'][i]:
                args.append(out['entities'][int(row.argmax())])
            dest=Atom(src.pred,tuple(args))
            if int(out['ops'][i].argmax())==0:facts.add(dest)
            else:facts.discard(dest)
        return target.with_facts(facts),True,vp


def graph_loss(model,task):
    out=model(task.demonstration,task.target,task.action)
    device=out['gate'].device
    causal=task.causal_source_atoms
    labels=torch.tensor([float(atom in causal) for atom,_ in out['observed']],device=device)
    gate=F.binary_cross_entropy_with_logits(out['gate'],labels)
    op=out['ops'].sum()*0;ptr=out['ops'].sum()*0;edit_count=arg_count=0
    for i,(atom,sign) in enumerate(out['observed']):
        if atom not in causal:continue
        op=op+F.cross_entropy(out['ops'][i:i+1],torch.tensor([0 if sign==1 else 1],device=device))
        edit_count+=1
        for j,src_arg in enumerate(atom.args):
            desired=task.alignment[src_arg]
            y=out['entities'].index(desired)
            ptr=ptr+F.cross_entropy(out['ptr'][i][j][None],torch.tensor([y],device=device))
            arg_count+=1
    return gate+.4*op/max(1,edit_count)+ptr/max(1,arg_count)
