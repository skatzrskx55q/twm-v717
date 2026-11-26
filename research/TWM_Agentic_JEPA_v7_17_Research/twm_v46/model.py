"""Inference-safe neural world transition by analogy between observed graphs.

No oracle, candidate effect enumeration, target ground-truth mapping, source
path labels, or search through target graph is accessed by this module.
The graph matrix construction only represents *observed* facts syntactically.
The neural model performs recurrent cross-graph message passing and predicts
which target entity fills each observed edit argument.

Limitations: copies predicates and add/remove signs from support transition,
only handles observed effect schemas, requires structurally related graphs,
and cannot identify genuine causality from a single noisy demonstration.
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from twm.schema import Atom, Action, World


def observed_changes(demo):
    before,after=demo.before.facts,demo.after.facts
    return [(a,1) for a in sorted(after-before)] + [(a,-1) for a in sorted(before-after)]


def adjacency(world, ids, device):
    """Syntactic directed relation-position matrices; no semantic transition."""
    ix={s:i for i,s in enumerate(ids)}
    mats={}
    for atom in world.facts:
        for i,u in enumerate(atom.args):
            for j,v in enumerate(atom.args):
                if i==j:continue
                key=(atom.pred,len(atom.args),i,j)
                if key not in mats:mats[key]=torch.zeros((len(ids),len(ids)),device=device)
                mats[key][ix[u],ix[v]]=1.
    return mats


class AnalogicalGraphTransition(nn.Module):
    """Shared-parameter cross-graph recurrent net; no fixed node vocabulary."""
    def __init__(self, hops=9, hidden=40):
        super().__init__();self.hops=hops
        # Shared updates across hops: learned state/memory balance and scorer.
        self.step_gate=nn.Parameter(torch.tensor(1.4))
        self.memory_gate=nn.Parameter(torch.tensor(-1.4))
        self.scorer=nn.Sequential(nn.Linear(8,hidden),nn.GELU(),nn.Linear(hidden,hidden//2),nn.GELU(),nn.Linear(hidden//2,1))
        self.edit_gate=nn.Sequential(nn.Linear(7,hidden//2),nn.GELU(),nn.Linear(hidden//2,1))

    def align(self, demo, target, action):
        dev=self.step_gate.device
        ss=tuple(sorted(demo.before.entities));tt=tuple(sorted(target.entities))
        si={v:i for i,v in enumerate(ss)};ti={v:i for i,v in enumerate(tt)}
        A=torch.zeros((len(ss),len(tt)),device=dev,dtype=torch.float64)
        for k,v in enumerate(demo.action.args):
            if k<len(action.args) and v in si and action.args[k] in ti:
                A[si[v],ti[action.args[k]]]=1.
        se={k:v.to(torch.float64) for k,v in adjacency(demo.before,ss,dev).items()}
        te={k:v.to(torch.float64) for k,v in adjacency(target,tt,dev).items()}
        # Canonical reduction order is independent of opaque relation names.
        shared=sorted(se.keys()&te.keys(),key=lambda k:(
            tuple(se[k].nonzero(as_tuple=False).flatten().tolist()),
            tuple(te[k].nonzero(as_tuple=False).flatten().tolist()),
            k[1],k[2],k[3]))
        pair_s=torch.stack([se[k] for k in shared]) if shared else None
        pair_t=torch.stack([te[k] for k in shared]) if shared else None
        h=A;best=A;last=torch.zeros_like(A)
        levels=[]
        for step in range(self.hops):
            # Stable reduction in float64; prevents relation-renaming from
            # changing evidence through accumulated float32 round-off.
            # Batched tensor contraction removes Python/hash iteration from
            # recurrent floating-point accumulation, preserving label invariance.
            msg=(torch.bmm(torch.matmul(pair_s,h),pair_t.transpose(1,2)).sum(0)
                 if pair_s is not None else torch.zeros_like(A))
            msg=torch.tanh(msg)
            h=A+torch.sigmoid(self.step_gate)*msg+torch.sigmoid(self.memory_gate)*h
            h=h/h.amax(dim=1,keepdim=True).clamp(min=1.)
            best=torch.maximum(best,h);last=msg
            levels.append(h)
        types=torch.tensor([[float(demo.before.entities[s]==target.entities[t]) for t in tt]
                            for s in ss],device=dev,dtype=torch.float64)
        feats=torch.stack([A,h,best,last,types,
                         (A.sum(1,keepdim=True)>0).float().expand_as(A),
                         (A.sum(0,keepdim=True)>0).float().expand_as(A),
                         torch.stack(levels).mean(0)],dim=-1)
        scores=self.scorer(feats.float()).squeeze(-1)
        return ss,tt,scores,best,A

    def forward(self,demo,target,action):
        ss,tt,scores,best,anchor=self.align(demo,target,action)
        si={v:i for i,v in enumerate(ss)}
        edits=observed_changes(demo)
        # Learn whether each support edit is causally transferable or incidental.
        gates=[];ptr=[]
        for atom,sign in edits:
            rows=[si[a] for a in atom.args if a in si]
            if not rows:
                feats=torch.zeros((7,),device=scores.device)
            else:
                z=best[rows]
                top=z.max(1).values
                sorted_z=z.topk(min(2,len(tt)),dim=1).values
                gap=(sorted_z[:,0]-sorted_z[:,1]).mean() if len(tt)>1 else top.mean()
                compat=[]
                for src_arg in atom.args:
                    srow=si[src_arg]
                    tmatch=torch.tensor([float(demo.before.entities[src_arg]==target.entities[e])
                                         for e in tt],device=scores.device)
                    compat.append((scores[srow].softmax(0)*tmatch).sum())
                feats=torch.stack([top.min(),top.mean(),top.max(),gap,
                                   torch.tensor(float(all(a in demo.action.args for a in atom.args)),device=scores.device,dtype=torch.float64),
                                   torch.tensor(float(len(atom.args))/4.,device=scores.device,dtype=torch.float64),
                                   torch.stack(compat).min()])
            gates.append(self.edit_gate(feats.float()).squeeze(-1))
            ptr.append([scores[si[a]] for a in atom.args])
        return dict(source_entities=ss,target_entities=tt,edits=edits,
                    gate=torch.stack(gates) if gates else scores.new_empty((0,)),
                    pointers=ptr,scores=scores,evidence=best)


@dataclass
class TransitionPrediction:
    world: World
    status: str       # predicted | abstained | unchanged
    changes: tuple
    confidence: float
    diagnostics: dict


@torch.no_grad()
def transition_predict(model, demo, target: World, action: Action,
                       gate_threshold=.55, evidence_threshold=.13, margin_threshold=.07):
    """Generate target facts by node pointers, never from target candidate list.

    *Abstained* is NOT an assertion that an action is invalid. Inference can
    decline to update when no sufficiently unique structural alignment exists.
    """
    model.eval();out=model(demo,target,action)
    before=set(target.facts);updated=set(before);changed=[];uncertain=[]
    confs=[]
    for i,(src,sign) in enumerate(out['edits']):
        prob=float(out['gate'][i].sigmoid().item())
        if prob<gate_threshold:continue
        args=[];conf=prob;unmatched=False
        for src_arg,row in zip(src.args,out['pointers'][i]):
            z=out['evidence'][out['source_entities'].index(src_arg)]
            vals=z.topk(min(2,len(z))).values
            if float(vals[0])<evidence_threshold or (len(vals)>1 and float(vals[0]-vals[1])<margin_threshold):
                unmatched=True
            probs=row.softmax(0)
            idx=int(row.argmax().item())
            dst_id=out['target_entities'][idx]
            if demo.before.entities[src_arg] != target.entities[dst_id]:
                unmatched=True
            args.append(dst_id);conf=min(conf,float(probs[idx]))
        if unmatched:
            uncertain.append(src.pred);continue
        dst=Atom(src.pred,tuple(args))
        if sign>0:updated.add(dst)
        else:updated.discard(dst)
        changed.append((dst,sign));confs.append(conf)
    if uncertain:
        # Never mutate a world on a partially uncertain edit.
        return TransitionPrediction(target.copy(),'abstained',(),min(confs) if confs else 0.,
                                    {'uncertain_edit_predicates':tuple(uncertain)})
    if not changed:
        return TransitionPrediction(target.copy(),'unchanged',(),0.,{'reason':'no_supported_transfer'})
    return TransitionPrediction(target.with_facts(updated),'predicted',tuple(changed),min(confs),
                                {'number_source_edits':len(out['edits'])})
