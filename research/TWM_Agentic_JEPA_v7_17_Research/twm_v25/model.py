"""TWM v2.5: shared-weight recurrent graph *evidence*, learned heads.

Inference uses ONLY a demonstration, target world's observable typed facts,
entity types, and requested action. No oracle, truth mapping, candidate atoms,
labelled paths, target transition, or symbolic path-search function is imported.

Important limitation: equality of relation labels/argument positions is provided
as an exact structural bias through edge_matrices() in v2.4. The neural net
learns how to propagate and score this evidence, not how to parse arbitrary
new logical expressions. New effect predicates are copied from the support
transition. This is not discovery of unknown physical laws.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from twm_v24.model import MultiHopTWM_V24,edge_matrices
from twm_v23.graph import GraphTWM_V23
from twm_v23.model import changes
from twm.schema import Atom


class AdaptiveCrossGraphAligner(nn.Module):
    """Anytime shared-parameter neural cross-graph aligner.

    A (source,target) pair's state is propagated repeatedly across matching
    typed directed edges. ONE set of parameters is shared over all steps,
    allowing extrapolation beyond the training depth. There is a finite
    safety cap; early stopping is judged by a small learned classifier over
    available *observed* edit endpoints, not by hidden path labels.
    """
    def __init__(self, max_steps=10, hidden=48, early_stop=True):
        super().__init__()
        self.max_steps=max_steps
        self.early_stop=early_stop
        self.step_gate=nn.Parameter(torch.tensor(2.0))
        self.memory_gate=nn.Parameter(torch.tensor(-2.0))
        # features: anchor,current,best,type,role,source_anchored,
        # target_anchored,relative_step,raw current-step message.
        self.scorer=nn.Sequential(nn.Linear(9,hidden),nn.GELU(),
                                  nn.Linear(hidden,hidden//2),nn.GELU(),
                                  nn.Linear(hidden//2,1))
        # Shared learned halting classifier, trained for all prefixes, never
        # supplied task.depth at inference. Features of the most promising
        # observed NON-action argument across target object candidates.
        self.halt_head=nn.Sequential(nn.Linear(4,16),nn.GELU(),nn.Linear(16,1))
        self.stop_threshold=.85

    def forward(self,demo,target,action,force_full=False):
        sids=tuple(sorted(demo.before.entities));tids=tuple(sorted(target.entities))
        dev=self.step_gate.device;S,T=len(sids),len(tids)
        si={v:i for i,v in enumerate(sids)};ti={v:i for i,v in enumerate(tids)}
        anchor=torch.zeros((S,T),device=dev)
        for pos,s in enumerate(demo.action.args):
            if pos<len(action.args) and s in si and action.args[pos] in ti:
                anchor[si[s],ti[action.args[pos]]]=1.
        se=edge_matrices(demo.before,sids,dev)
        te=edge_matrices(target,tids,dev)
        # Graph construction is SYNTACTIC, not a semantic transition oracle.
        pairs=[(se[x],te[x]) for x in sorted(se.keys()&te.keys())]
        src_anchor=(anchor.sum(1,keepdim=True)>0).float().expand(-1,T)
        tgt_anchor=(anchor.sum(0,keepdim=True)>0).float().expand(S,-1)
        roles=anchor.clone()
        types=torch.tensor([[float(demo.before.entities[s]==target.entities[t])
                        for t in tids] for s in sids],device=dev)
        edited=[s for a,sign in changes(demo) for s in a.args
                if s in si and s not in demo.action.args]
        edited_rows=sorted({si[s] for s in edited})
        h=anchor
        best=anchor
        scores=None
        step_scores=[]
        halts=[]
        used=0
        with torch.set_grad_enabled(torch.is_grad_enabled()):
            for k in range(self.max_steps):
                msg=torch.zeros_like(h)
                for sm,tm in pairs:
                    msg=msg+sm@h@tm.T
                msg=torch.tanh(msg)
                h=anchor + torch.sigmoid(self.step_gate)*msg + torch.sigmoid(self.memory_gate)*h
                h=h/h.max(dim=1,keepdim=True).values.clamp(min=1.)
                best=torch.maximum(best,h)
                step=torch.full_like(h,float(k+1)/self.max_steps)
                feats=torch.stack((anchor,h,best,types,roles,src_anchor,tgt_anchor,step,msg),dim=-1)
                scores=self.scorer(feats).squeeze(-1)
                step_scores.append(scores)
                if edited_rows:
                    # No ground-truth source causal edit selection: only the
                    # user-provided before/after difference is examined.
                    sub_best=best[edited_rows]
                    sorted_support=sub_best.topk(min(2,T),dim=1).values
                    top=sorted_support[:,0]
                    margin=(sorted_support[:,0]-sorted_support[:,1]) if T>1 else top
                    # strongest changed non-action source arg, even if others
                    # are incidental/noise; head learns likely completion.
                    stats=torch.stack([top.max(),margin.max(),
                                      (top>.35).float().mean(),
                                      (sub_best>.35).float().sum(dim=1).mean()])
                else:
                    stats=torch.stack([best.max(),torch.tensor(0.,device=dev),
                                      torch.tensor(1.,device=dev),
                                      torch.tensor(1.,device=dev)])
                stop_logit=self.halt_head(stats)
                halts.append(stop_logit.squeeze())
                used=k+1
                # Only apply early stopping in actual inference. It can be
                # disabled to evaluate a fixed-cap comparable model.
                if self.early_stop and not self.training and not force_full and k>=1:
                    if float(torch.sigmoid(stop_logit.detach()))>self.stop_threshold:
                        break
        return sids,tids,scores,{
            'anchor':anchor,'best':best,'per_step_scores':step_scores,
            'halt_logits':torch.stack(halts),'used_steps':used,
            'edited_rows':edited_rows,
        }


class AdaptiveTWMV25(MultiHopTWM_V24):
    def __init__(self,max_steps=10,early_stop=True,graph_checkpoint=None):
        super().__init__(dim=48,hops=4,graph_checkpoint=graph_checkpoint)
        self.aligner=AdaptiveCrossGraphAligner(max_steps=max_steps,hidden=48,early_stop=early_stop)
        self.hops=max_steps

    def forward(self,demo,target,action):
        with torch.no_grad():
            old=GraphTWM_V23.forward(self,demo,target,action)
        sids,tids,logits,evidence=self.aligner(demo,target,action)
        index_s={v:i for i,v in enumerate(sids)}
        mixing=torch.sigmoid(self.mix)
        new_ptr=[];new_gates=[]
        for item,(atom,sign) in enumerate(old['observed']):
            rows=[]
            for src in atom.args:
                src_scores=logits[index_s[src],:]
                old_row=old['ptr'][item][len(rows)]
                old_order=torch.stack([old_row[old['entities'].index(t)] for t in tids])
                rows.append((1-mixing)*old_order+mixing*src_scores)
            new_ptr.append(rows)
            if atom.args:
                strengths=torch.stack([logits[index_s[s],:].max() for s in atom.args])
                covered=sum(s in demo.action.args for s in atom.args)/len(atom.args)
                features=torch.stack([old['gate'][item].clamp(-30,30)/10,
                                      strengths.min(),strengths.mean(),strengths.max(),
                                      torch.tensor(covered,device=logits.device)])
                new_gates.append(self.transfer_gate(features).squeeze())
            else:new_gates.append(old['gate'][item])
        old['gate']=torch.stack(new_gates) if new_gates else old['gate']
        old['ptr']=new_ptr;old['entities']=tids
        old['reasoning']=evidence
        return old

    @torch.no_grad()
    def predict_audited(self,demo,target,action,valid_threshold=.5,
                        edit_threshold=.5,pointer_margin=.1):
        """Returns (world,valid,prob,diagnostics); refuses ambiguous edits.

        Confidence test is a conservative postprocessing safety policy, NOT an
        oracle, and is not itself the learned world model. Uncertainty is
        explicit: an abstained prediction MUST NOT be treated as a full state.
        """
        self.eval()
        out=self.forward(demo,target,action)
        vp=float(out['validity'].sigmoid())
        diagnostic={'reasoning_steps':out['reasoning']['used_steps'],
                    'abstained_edits':[],'applied_edits':0,
                    'status':'complete'}
        if vp<valid_threshold:
            diagnostic['status']='invalid_action'
            return target.copy(),False,vp,diagnostic
        facts=set(target.facts)
        for i,(src,_) in enumerate(out['observed']):
            if float(out['gate'][i].sigmoid())<edit_threshold:
                continue
            args=[];abstained=False
            for j,row in enumerate(out['ptr'][i]):
                if len(row)>1:
                    top=torch.topk(row,2).values
                    margin=float(top[0]-top[1])
                    if margin<pointer_margin:
                        diagnostic['abstained_edits'].append({
                            'predicate':src.pred,'argument_position':j,
                            'top2_margin':margin,
                            'reason':'entity_alignment_ambiguous'})
                        abstained=True;break
                args.append(out['entities'][int(row.argmax())])
            if abstained:continue
            dest=Atom(src.pred,tuple(args))
            if int(out['ops'][i].argmax())==0:facts.add(dest)
            else:facts.discard(dest)
            diagnostic['applied_edits']+=1
        if diagnostic['abstained_edits']:
            diagnostic['status']='partial_ambiguous'
        return target.with_facts(facts),True,vp,diagnostic

    @torch.no_grad()
    def predict(self,demo,target,action,valid_threshold=.5,edit_threshold=.5):
        """Safe-by-default: ties are not silently resolved by entity ordering.

        Use predict_audited() when the caller must distinguish a partial state
        from a complete predicted state.
        """
        w,valid,p,_=self.predict_audited(demo,target,action,
                          valid_threshold=valid_threshold,edit_threshold=edit_threshold)
        return w,valid,p


def adaptive_loss(model,task,depth,halt_weight=.1):
    # Supervised pointers only use training labels, never inference data.
    out=model(task.demonstration,task.target,task.action)
    dev=out['validity'].device
    pointer=out['validity']*0
    count=0
    if task.valid:
        for i,(atom,_) in enumerate(out['observed']):
            if atom not in task.causal_source_atoms: continue
            for j,s in enumerate(atom.args):
                gt=out['entities'].index(task.alignment[s])
                pointer=pointer+F.cross_entropy(out['ptr'][i][j][None],
                                   torch.tensor([gt],device=dev))
                count+=1
    desired=torch.tensor([float(atom in task.causal_source_atoms)
                     for atom,_ in out['observed']],device=dev)
    gate=F.binary_cross_entropy_with_logits(out['gate'],desired) if len(desired) else pointer*0
    halts=out['reasoning']['halt_logits']
    # Synthetic step labels are used exclusively for supervised training.
    # We do NOT feed task.hops, task.truth or task.alignment to the model.
    if depth is not None:
        targets=torch.tensor([float(i+1>=depth) for i in range(len(halts))],device=dev)
        halt=F.binary_cross_entropy_with_logits(halts,targets)
    else:halt=halts.sum()*0
    return pointer/max(count,1)+.5*gate+halt_weight*halt
