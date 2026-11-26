"""Few-shot neural effect generator WITHOUT pre-enumerated target edit candidates.

Input: one observed transition (a support example), target World and Action.
Generate: output Atom objects with a pointer over target action argument slots.
Predicates are *copied* from observed edits, so previously unseen strings work.
The model LEARNS which observed edits are causal and how to rebind their args.

No oracle, candidate_atoms, hidden rule templates, or semantic rule executor here.
This is a constrained example-conditioned generator, NOT unconstrained creation
of entirely novel predicate vocabulary.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from twm.schema import Atom, Action, World, bind_pattern
from twm_v2.model import TWM_JEPA_V2
from .types import Demonstration

MAX_ARGS=4
FEATURE_SIZE=MAX_ARGS*MAX_ARGS+MAX_ARGS+3  # argument equality grid + presence + sign, arity, repeats


def changes(demo: Demonstration):
    """Observed data delta only, not a target-state semantic oracle."""
    added=demo.after.facts-demo.before.facts
    removed=demo.before.facts-demo.after.facts
    return [(a,1) for a in sorted(added)]+[(a,-1) for a in sorted(removed)]


def edit_features(atom,sign,action):
    """Pure syntactic identity matrix, invariant under renaming entity IDs."""
    grid=[]
    for j in range(MAX_ARGS):
        grid.extend(float(j < len(atom.args) and k < len(action.args) and
                          atom.args[j]==action.args[k]) for k in range(MAX_ARGS))
    counts=[float(j < len(atom.args)) for j in range(MAX_ARGS)]
    repeats=len(atom.args)-len(set(atom.args))
    return grid+counts+[float(sign==1),len(atom.args)/MAX_ARGS,repeats/MAX_ARGS]


class DemonstrationEffectDecoder(nn.Module):
    def __init__(self,dim=48):
        super().__init__()
        self.backbone=nn.Sequential(nn.Linear(FEATURE_SIZE,dim),nn.GELU(),
                                    nn.Linear(dim,dim),nn.GELU())
        self.gate=nn.Linear(dim,1)
        self.op=nn.Linear(dim,2)  # add / remove
        # One learned pointer distribution for each source atom argument position.
        self.roles=nn.Linear(dim,MAX_ARGS*MAX_ARGS)

    def forward(self, demo: Demonstration):
        observed=changes(demo)
        device=self.gate.weight.device
        if not observed:
            return {'observed':[], 'gate':torch.empty((0,),device=device),
                    'ops':torch.empty((0,2),device=device),
                    'roles':torch.empty((0,MAX_ARGS,MAX_ARGS),device=device)}
        x=torch.tensor([edit_features(atom,sign,demo.action) for atom,sign in observed],
                        dtype=torch.float32,device=device)
        h=self.backbone(x)
        return {'observed':observed,'gate':self.gate(h).squeeze(-1),
                'ops':self.op(h), 'roles':self.roles(h).view(-1,MAX_ARGS,MAX_ARGS)}


class TWM_V23(nn.Module):
    def __init__(self,dim=48, valid_checkpoint=None):
        super().__init__()
        self.effect_decoder=DemonstrationEffectDecoder(dim)
        # Reuse the NEURAL validity head from v2.2; no oracle at inference.
        # The source code of v2 is kept intact for reproducible comparison.
        # Load only weights + inference class; never import twm_v2.train (uses oracle).
        weights=torch.load(valid_checkpoint or 'checkpoints/twm_v2_hardneg_only.pt',
                           weights_only=True,map_location='cpu')
        assert weights.get('version')=='twm_v2_relational'
        self.validity=TWM_JEPA_V2(dim=weights['dim'],layers=weights['layers'])
        self.validity.load_state_dict(weights['model'])
        for p in self.validity.parameters(): p.requires_grad_(False)
        self.validity.eval()

    def train(self,mode=True):
        super().train(mode)
        self.validity.eval()  # frozen pretrained neural condition checker
        return self

    def forward(self,demo:Demonstration,target:World,action:Action):
        edits=self.effect_decoder(demo)
        # Deliberately DO NOT call validity.transition.forward(), which builds
        # a candidate list. Only neural matcher + validity head are needed.
        rule=target.rules.get(action.name)
        signature=(rule is not None and len(rule.params)==len(action.args))
        device=self.effect_decoder.gate.weight.device
        if signature:
            cond=[bind_pattern(c,rule,action) for c in rule.conditions]
            match=self.validity.transition.matcher(cond,sorted(target.facts),target.entities)
            if len(match.evidence):
                mean=match.evidence.mean();mini=match.evidence.min();maxi=match.evidence.max()
            else:
                mean=mini=maxi=torch.ones((),device=device)
            summary=torch.stack([mean,mini,maxi,mean*mini,
                                 torch.ones((),device=device),
                                 torch.tensor(min(len(cond),8)/8,device=device)])
        else:
            summary=torch.tensor([1.,1.,1.,1.,0.,0.],device=device)
        valid_logit=self.validity.transition.valid_head(self.validity.transition.rule_summary(summary)).squeeze()
        return dict(**edits, validity=valid_logit)

    @torch.no_grad()
    def predict(self,demo:Demonstration,target:World,action:Action,valid_threshold=.5,
                edit_threshold=.5):
        self.eval()
        output=self(demo,target,action)
        vp=float(output['validity'].sigmoid().item())
        if vp < valid_threshold: return target.copy(),False,vp
        updated=set(target.facts)
        for i,(src,sign) in enumerate(output['observed']):
            confidence=output['gate'][i].sigmoid().item()
            if confidence<edit_threshold: continue
            if len(action.args)==0 and src.args: continue
            pred_role=output['roles'][i,:,:len(action.args)].argmax(dim=-1).tolist() if action.args else []
            dst=Atom(src.pred,tuple(action.args[pred_role[j]] for j in range(len(src.args))))
            if output['ops'][i].argmax().item()==0: updated.add(dst)
            else: updated.discard(dst)
        return target.with_facts(updated),True,vp


def supervised_loss(model,task):
    out=model(task.demonstration,task.target,task.action)
    causal=task.causal_source_atoms
    device=out['gate'].device
    is_causal=torch.tensor([float(atom in causal) for atom,_ in out['observed']],device=device)
    gate_loss=F.binary_cross_entropy_with_logits(out['gate'],is_causal) if len(is_causal) else out['gate'].sum()*0
    op_loss=out['ops'].sum()*0; role_loss=out['roles'].sum()*0
    c=0; r=0
    for i,(atom,sign) in enumerate(out['observed']):
        if atom not in causal: continue
        op_loss=op_loss+F.cross_entropy(out['ops'][i:i+1],
                          torch.tensor([0 if sign==1 else 1],device=device))
        c+=1
        for j,arg in enumerate(atom.args):
            # Labels from the OBSERVED support action, not the target oracle.
            role=task.demonstration.action.args.index(arg)
            role_loss=role_loss+F.cross_entropy(out['roles'][i,j,:len(task.action.args)][None],
                                                torch.tensor([role],device=device))
            r+=1
    loss=gate_loss+0.5*op_loss/max(1,c)+role_loss/max(1,r)
    return loss,dict(gate=float(gate_loss.detach()),op=float((op_loss/max(1,c)).detach()),
                     role=float((role_loss/max(1,r)).detach()))
