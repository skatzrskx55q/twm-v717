"""Trainable recurrent *joint graph* alignment for multi-hop effect pointers.

No oracle, training labels, rule executor, or target effect candidate list is
used here. Inputs: one observed transition, a target graph, target action.

Structured edge comparison is an inductive bias: matching opaque predicate
strings and argument positions is a SYNTACTIC operation, not learned semantics.
The recurrent message passing / pointer scorer are trainable. Output predicate
is copied from support edits; this is NOT open-vocabulary law discovery.
"""
from __future__ import annotations
from collections import defaultdict
import torch
from torch import nn
from torch.nn import functional as F
from twm.schema import Atom
from twm_v23.graph import GraphDecoder,GraphTWM_V23
from twm_v23.model import changes


def edge_matrices(world,ids,device):
    """Syntactic directed typed adjacency matrices; no traversal or path search."""
    index={obj:i for i,obj in enumerate(ids)}
    grouped=defaultdict(list)
    for atom in world.facts:
        for i,u in enumerate(atom.args):
            for j,v in enumerate(atom.args):
                if i==j:continue
                grouped[(atom.pred,len(atom.args),i,j)].append((index[u],index[v]))
    mats={}
    for signature,pairs in grouped.items():
        mat=torch.zeros((len(ids),len(ids)),device=device)
        for i,j in pairs:mat[i,j]=1.
        mats[signature]=mat
    return mats


class RecurrentCrossGraphAligner(nn.Module):
    """Learned propagation across matched, direction-aware relations.

    A pair (source node, target node) can receive evidence from aligned
    neighbours. Repetition allows 2+ hops; no paths are explicitly enumerated.
    Action argument alignments are known syntactically as boundary conditions.
    """
    def __init__(self,hops=4,hidden=48):
        super().__init__();self.hops=hops
        # Independent learned gates for each propagation depth, shared over nodes.
        self.step_gates=nn.Parameter(torch.ones(hops)*2.)
        self.memory_gates=nn.Parameter(torch.ones(hops)*(-2.))
        self.scorer=nn.Sequential(nn.Linear(hops+5,hidden),nn.GELU(),
                                  nn.Linear(hidden,hidden//2),nn.GELU(),
                                  nn.Linear(hidden//2,1))

    def forward(self,demo,target,action):
        sids=tuple(sorted(demo.before.entities));tids=tuple(sorted(target.entities))
        dev=self.step_gates.device;S,T=len(sids),len(tids)
        sind={v:i for i,v in enumerate(sids)};tind={v:i for i,v in enumerate(tids)}
        anchor=torch.zeros((S,T),device=dev)
        for k,s in enumerate(demo.action.args):
            if k<len(action.args) and s in sind and action.args[k] in tind:
                anchor[sind[s],tind[action.args[k]]]=1.
        s_edges=edge_matrices(demo.before,sids,dev)
        t_edges=edge_matrices(target,tids,dev)
        shared=tuple(sorted(set(s_edges)&set(t_edges)))
        h=anchor
        timeline=[]
        for k in range(self.hops):
            # Differentiable graph-constrained propagation: trainable gates
            # determine whether each message survives; no symbolic path join.
            msg=torch.zeros_like(h)
            for signature in shared:
                msg=msg + s_edges[signature] @ h @ t_edges[signature].T
            msg=torch.tanh(msg)
            h=anchor + torch.sigmoid(self.step_gates[k])*msg + \
                     torch.sigmoid(self.memory_gates[k])*h
            # Per-source normalization avoids favouring high-degree branches.
            h=h/(h.max(dim=1,keepdim=True).values.clamp(min=1.))
            timeline.append(h)
        roles=torch.zeros_like(anchor)
        for i,s in enumerate(sids):
            for j,t in enumerate(tids):
                roles[i,j]=float(s in demo.action.args and t in action.args)
        types=torch.tensor([[float(demo.before.entities[s]==target.entities[t])
                             for t in tids] for s in sids],device=dev)
        score_feats=torch.stack([anchor,*timeline,types,roles,
                                 (anchor.sum(dim=1,keepdim=True)>0).float().expand(-1,T),
                                 (anchor.sum(dim=0,keepdim=True)>0).float().expand(S,-1)],dim=-1)
        assert score_feats.shape[-1]==self.hops+5
        scores=self.scorer(score_feats).squeeze(-1)
        return sids,tids,scores,{'anchor':anchor,'levels':timeline}


class MultiHopTWM_V24(GraphTWM_V23):
    def __init__(self,dim=48,hops=4,valid_checkpoint=None,graph_checkpoint=None):
        super().__init__(dim,valid_checkpoint)
        if graph_checkpoint:
            checkpoint=torch.load(graph_checkpoint,weights_only=True,map_location='cpu')
            self.graph.load_state_dict(checkpoint['decoder'])
        for p in self.graph.parameters():p.requires_grad_(False)
        self.aligner=RecurrentCrossGraphAligner(hops,dim)
        self.mix=nn.Parameter(torch.tensor(0.))
        self.hops=hops
        # A learned confidence for whether a demo edit has a structurally
        # transferable argument, not the old 1-hop-only causal gate.
        self.transfer_gate=nn.Sequential(nn.Linear(5,32),nn.GELU(),
                                         nn.Linear(32,1))

    def train(self,mode=True):
        super().train(mode);self.graph.eval();return self

    def forward(self,demo,target,action):
        # Gate and ADD/REMOVE head from the pretrained v2.3 graph model.
        with torch.no_grad():
            old=super().forward(demo,target,action)
        sids,tids,logits,evidence=self.aligner(demo,target,action)
        index_s={v:i for i,v in enumerate(sids)}
        order_t={v:i for i,v in enumerate(tids)}
        mixing=torch.sigmoid(self.mix)
        new_ptr=[];new_gates=[]
        for item,(atom,sign) in enumerate(old['observed']):
            rows=[]
            for j,s in enumerate(atom.args):
                src_scores=logits[index_s[s],:]
                # Important: v2.3 prior is frozen, so old 1-hop support is
                # retained while the recurrent scorer learns deep chains.
                old_row=old['ptr'][item][j]
                old_order=torch.stack([old_row[old['entities'].index(t)] for t in tids])
                rows.append((1-mixing)*old_order+mixing*src_scores)
            new_ptr.append(rows)
            if atom.args:
                strengths=torch.stack([logits[index_s[s],:].max() for s in atom.args])
                covered=sum(s in demo.action.args for s in atom.args)/len(atom.args)
                vals=torch.stack([old['gate'][item].clamp(-30,30)/10,
                                 strengths.min(),strengths.mean(),
                                 strengths.max(),
                                 torch.tensor(covered,device=logits.device)])
                new_gates.append(self.transfer_gate(vals).squeeze())
            else:
                new_gates.append(old['gate'][item])
        old['gate']=torch.stack(new_gates) if new_gates else old['gate']
        old['ptr']=new_ptr;old['entities']=tids
        return old


def multi_hop_loss(model,task):
    out=model(task.demonstration,task.target,task.action)
    device=out['validity'].device
    pointer=out['validity']*0
    n=0
    # Valid examples only carry supervised pointer targets; invalid examples
    # check the neural legality head and unchanged state via inference tests.
    if task.valid:
        for i,(atom,sign) in enumerate(out['observed']):
            if atom not in task.causal_source_atoms:continue
            for j,src_arg in enumerate(atom.args):
                correct=out['entities'].index(task.alignment[src_arg])
                pointer=pointer+F.cross_entropy(out['ptr'][i][j][None],
                                     torch.tensor([correct],device=device))
                n+=1
    desired=torch.tensor([float(atom in task.causal_source_atoms)
                           for atom,_ in out['observed']],device=device)
    gate=F.binary_cross_entropy_with_logits(out['gate'],desired) if len(desired) else pointer*0
    return pointer/max(n,1) + 0.5*gate
