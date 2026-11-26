"""Evaluation-only simplistic syntactic safety control, NOT neural inference.

Uses the SAME v2.8 neural aligner/selector plus a hand-authored threshold on
local tuple-position agreement (last two alignment statistics). It isolates
whether the v2.9 learned head adds anything beyond manual incident matching.
"""
from twm_v28.model import NeuralGraphBinder,V28Predictor,load as load_v28
from .predictor import feature_rows
import torch

class SimpleIncidentBinder(NeuralGraphBinder):
    @torch.no_grad()
    def map_entities(self,source,target,action,required):
        mapping,margin,steps=super().map_entities(source,target,action,required)
        key=(id(source),id(target),action.args)
        if mapping is None:return None,margin,steps
        rows=feature_rows(self.cache[key],required,set(source.action.args),source.before,target)
        if any(row[-2]<.999 for row in rows):return None,0.,steps
        return mapping,margin,steps

def load_baseline(checkpoints='checkpoints'):
    v=load_v28(checkpoints=checkpoints,selector_variant='v28',max_steps=10)
    return V28Predictor(SimpleIncidentBinder(v.binder.aligner),v.selector)
