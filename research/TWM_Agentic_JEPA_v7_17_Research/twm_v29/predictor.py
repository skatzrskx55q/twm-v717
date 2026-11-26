"""V2.9 neural evidence-sufficiency calibration on top of v2.8.

This module is INFERENCE-ONLY. It must not import the synthetic data generator,
causal oracle, label mappings, or symbolic baseline. The learned calibration
head receives ONLY neural cross-graph alignment activations, not graph-search
outcomes. It can abstain if unseen structures make target grounding unreliable.

Limits: calibration is distribution dependent; this is not a proof of causal
identifiability. Exact predicate/argument-position correspondence remains a
hand-authored *representation bias* in upstream v2.5.
"""
from __future__ import annotations
from pathlib import Path
import torch
from torch import nn
from twm_v28.model import NeuralGraphBinder, V28Predictor, load as load_v28

class GroundingConfidence(nn.Module):
    """Tiny learned binary head over *model-generated* support statistics."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(8))
        self.register_buffer("std",torch.ones(8))
        self.net=nn.Sequential(nn.Linear(8,24),nn.GELU(),nn.Linear(24,12),
                               nn.GELU(),nn.Linear(12,1))
    def forward(self,x):return self.net((x-self.mean)/self.std).squeeze(-1)


def feature_rows(cache_entry, required, anchored, source_world=None, target_world=None):
    """No truth/known entity maps: just neural scores, neural recurrent evidence."""
    source_ids,target_ids,scores,ev=cache_entry
    si={x:i for i,x in enumerate(source_ids)}
    rows=[]
    for name in required:
        if name in anchored:continue
        if name not in si:continue
        i=si[name]
        score=scores[i];b=ev['best'][i]
        v=scores[i].topk(min(2,len(target_ids))).values
        q=b.topk(min(2,len(target_ids))).values
        gap=float((v[0]-v[1]).detach()) if len(v)>1 else float(v[0].detach())
        gap_b=float((q[0]-q[1]).detach()) if len(q)>1 else float(q[0].detach())
        max_b=float(q[0].detach())
        # Support values are scale-normalized but not guaranteed calibrated.
        # Local incident relation *syntax* (predicate, arity, argument slot):
        # a learnable hint for whether the neural best match is structurally
        # supported. No traversal, no causal laws, no oracle and no outcome.
        incident_source=set();incident_target=set()
        if source_world is not None and target_world is not None:
            target_name=target_ids[int(score.argmax().detach())]
            incident_source={(a.pred,len(a.args),k) for a in source_world.facts
                             for k,obj in enumerate(a.args) if obj==name}
            incident_target={(a.pred,len(a.args),k) for a in target_world.facts
                             for k,obj in enumerate(a.args) if obj==target_name}
        shared=len(incident_source & incident_target)
        cover=shared/max(1,len(incident_source))
        jacc=shared/max(1,len(incident_source | incident_target))
        rows.append([max_b,gap_b,float(v[0].detach())/20.,gap/20.,
                     float((b>.5).float().sum().detach())/max(len(target_ids),1),
                     float(ev['used_steps'])/10.,cover,jacc])
    return rows


class ConfidenceNeuralBinder(NeuralGraphBinder):
    def __init__(self,aligner,confidence:GroundingConfidence, threshold=.5, **kwargs):
        super().__init__(aligner,**kwargs)
        self.confidence=confidence.eval();self.threshold=threshold
        self.rejected=0;self.inspected=0

    @torch.no_grad()
    def support_scores(self, source,target,action,required):
        # Calls super first to populate the same per-request neural cache.
        mapping,margin,steps=super().map_entities(source,target,action,required)
        key=(id(source),id(target),action.args)
        entry=self.cache.get(key)
        if entry is None:return mapping,[]
        anchored=set(source.action.args)
        rows=feature_rows(entry,required,anchored,source.before,target)
        if not rows:return mapping,[]
        f=torch.tensor(rows,dtype=torch.float32,device=next(self.confidence.parameters()).device)
        p=self.confidence(f).sigmoid().detach().cpu().tolist()
        return mapping,p

    @torch.no_grad()
    def map_entities(self,source,target,action,required):
        mapping,p=self.support_scores(source,target,action,required)
        self.inspected+=len(p)
        if any(x<self.threshold for x in p):
            self.rejected+=1
            return None,min(p),self.aligner.max_steps
        if mapping is None:return None,0.,self.aligner.max_steps
        return mapping, min(p) if p else 1.,self.aligner.max_steps


def load(checkpoints='checkpoints',threshold=.5,gate_threshold=.5,max_steps=10,validity=True):
    """Initialize from v2.8 checkpoint + independent trained v2.9 head."""
    base=load_v28(checkpoints=checkpoints,max_steps=max_steps,
                  threshold=threshold,validity=validity,selector_variant='v28')
    path=Path(checkpoints)/'twm_v29_grounding.pt'
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state.get('version')!='twm_v29_grounding_v1':
        raise ValueError('Unknown grounding checkpoint')
    gate=GroundingConfidence();gate.load_state_dict(state['state_dict']);gate.eval()
    binder=ConfidenceNeuralBinder(base.binder.aligner,gate,threshold=gate_threshold)
    return V28Predictor(binder,base.selector,threshold,
                        validity_predictor=base.validity_predictor)
