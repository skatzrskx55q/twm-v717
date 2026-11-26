"""Sparse, mathematically equivalent implementation of v2.5 graph messages.

This changes numerical EXECUTION, not learned weights or knowledge: a sum of
matching edge-pair messages replaces dense adjacency matrix products.
No graph traversal, path search, rule interpreter or ground-truth lookup occurs.
"""
from __future__ import annotations
from collections import defaultdict
import torch
from twm_v25.model import AdaptiveCrossGraphAligner
from twm_v25.model import AdaptiveTWMV25
from twm_v23.model import changes


def edge_list(world, ids):
    ix={obj:i for i,obj in enumerate(ids)}
    edges=defaultdict(set)
    for atom in world.facts:
        for i,u in enumerate(atom.args):
            for j,v in enumerate(atom.args):
                if i != j:
                    edges[(atom.pred,len(atom.args),i,j)].add((ix[u],ix[v]))
    return edges


class SparseAdaptiveAligner(AdaptiveCrossGraphAligner):
    def forward(self,demo,target,action,force_full=False):
        sids=tuple(sorted(demo.before.entities));tids=tuple(sorted(target.entities))
        dev=self.step_gate.device;S,T=len(sids),len(tids)
        si={v:i for i,v in enumerate(sids)};ti={v:i for i,v in enumerate(tids)}
        anchor=torch.zeros((S,T),device=dev)
        for pos,s in enumerate(demo.action.args):
            if pos<len(action.args) and s in si and action.args[pos] in ti:
                anchor[si[s],ti[action.args[pos]]]=1.
        se=edge_list(demo.before,sids);te=edge_list(target,tids)
        group=[]
        for signature in sorted(se.keys() & te.keys()):
            src=sorted(se[signature]);tar=sorted(te[signature])
            u=torch.tensor([x[0] for x in src],device=dev,dtype=torch.long)
            v=torch.tensor([x[1] for x in src],device=dev,dtype=torch.long)
            a=torch.tensor([x[0] for x in tar],device=dev,dtype=torch.long)
            b=torch.tensor([x[1] for x in tar],device=dev,dtype=torch.long)
            dst=(u[:,None]*T+a[None,:]).reshape(-1)
            read=(v[:,None]*T+b[None,:]).reshape(-1)
            group.append((dst,read))
        src_anchor=(anchor.sum(1,keepdim=True)>0).float().expand(-1,T)
        tgt_anchor=(anchor.sum(0,keepdim=True)>0).float().expand(S,-1)
        roles=anchor.clone()
        types=torch.tensor([[float(demo.before.entities[s]==target.entities[t])
                        for t in tids] for s in sids],device=dev)
        edited=[s for a,sign in changes(demo) for s in a.args
                if s in si and s not in demo.action.args]
        edited_rows=sorted({si[s] for s in edited})
        h=anchor;best=anchor;step_scores=[];halts=[];used=0
        for k in range(self.max_steps):
            msg_flat=torch.zeros((S*T,),device=dev)
            for dst,read in group:
                msg_flat.index_add_(0,dst,h.flatten()[read])
            msg=torch.tanh(msg_flat.view(S,T))
            h=anchor+torch.sigmoid(self.step_gate)*msg+torch.sigmoid(self.memory_gate)*h
            h=h/h.max(dim=1,keepdim=True).values.clamp(min=1.)
            best=torch.maximum(best,h)
            step=torch.full_like(h,float(k+1)/self.max_steps)
            feats=torch.stack((anchor,h,best,types,roles,src_anchor,tgt_anchor,step,msg),dim=-1)
            scores=self.scorer(feats).squeeze(-1)
            step_scores.append(scores)
            if edited_rows:
                sub_best=best[edited_rows]
                top2=sub_best.topk(min(2,T),dim=1).values
                top=top2[:,0]
                margin=(top2[:,0]-top2[:,1]) if T>1 else top
                stats=torch.stack([top.max(),margin.max(),(top>.35).float().mean(),
                                   (sub_best>.35).float().sum(dim=1).mean()])
            else:
                stats=torch.stack([best.max(),torch.tensor(0.,device=dev),
                                   torch.tensor(1.,device=dev),
                                   torch.tensor(1.,device=dev)])
            stop_logit=self.halt_head(stats).squeeze()
            halts.append(stop_logit);used=k+1
            if self.early_stop and not self.training and not force_full and k>=1:
                if float(torch.sigmoid(stop_logit.detach()))>self.stop_threshold:break
        return sids,tids,scores,{
            'anchor':anchor,'best':best,'per_step_scores':step_scores,
            'halt_logits':torch.stack(halts),'used_steps':used,'edited_rows':edited_rows}


def load(path='checkpoints/twm_v25_anytime.pt',early_stop=True):
    """Reuse all pretrained v2.5 parameters without retraining."""
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved.get('version')!='twm_v25_anytime':
        raise ValueError('Not a v2.5 compatible pretrained checkpoint')
    model=AdaptiveTWMV25(max_steps=saved['max_steps'],early_stop=early_stop,
                          graph_checkpoint='checkpoints/twm_v23_graph_pointer.pt')
    model.transfer_gate.load_state_dict(saved['transfer_gate'])
    model.mix.data.copy_(saved['mix'])
    fast=SparseAdaptiveAligner(max_steps=model.aligner.max_steps,early_stop=early_stop)
    fast.load_state_dict(saved['aligner'])
    model.aligner=fast
    model.eval()
    return model
