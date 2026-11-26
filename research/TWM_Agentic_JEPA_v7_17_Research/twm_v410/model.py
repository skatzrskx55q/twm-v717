"""Inference-only behavioral verification for cross-world predicate transfer.

The external environment executes ProbeRequest; this module NEVER synthesizes
probe results or reads a causal truth map. A controlled intervention on an
individually named relation is an explicit experimental affordance, not a
claim that arbitrary relations are physically manipulable.

A learned pair scorer estimates profile agreement; an evidence-consistency
veto prevents confident mismatches being relabelled as correspondences.
Active probing is a transparent algorithm (not a trained neural policy).
"""
from dataclasses import dataclass
from collections import defaultdict
import math
import torch
from torch import nn
from twm.schema import Atom,World
from twm_v47.model import transition_predict as neural_graph_predict
from twm_v46.model import observed_changes

CONTEXTS=tuple(tuple((i>>j)&1 for j in range(3)) for i in range(8))
INPUT_DIM=34

@dataclass(frozen=True)
class ProbeRequest:
    relation: str
    context: tuple

@dataclass(frozen=True)
class ProbeObservation:
    request: ProbeRequest
    before: World
    after: World

@dataclass
class SemanticDecision:
    status: str
    relation: str|None
    confidence: float
    diagnostic: dict

@dataclass
class VerifiedTransfer:
    status: str
    world: World
    changes: tuple
    confidence: float
    diagnostic: dict

class BehavioralCorrespondenceNet(nn.Module):
    def __init__(self,hidden=64):
        super().__init__();self.hidden=hidden
        self.net=nn.Sequential(nn.Linear(INPUT_DIM,hidden),nn.GELU(),
            nn.Linear(hidden,hidden//2),nn.GELU(),nn.Linear(hidden//2,1))
    def forward(self,x):return self.net(x).squeeze(-1)

def pair_features(source,observed):
    """source: complete 8-result profile; observed: {context_index: measured 0/1}."""
    vals=[float(observed.get(i,0)) for i in range(8)]
    mask=[float(i in observed) for i in range(8)]
    differences=[abs(float(source[i])-vals[i])*mask[i] for i in range(8)]
    return torch.tensor([*map(float,source),*vals,*mask,*differences,
           sum(1.-differences[i] for i in observed)/max(1,len(observed)),len(observed)/8.],
           dtype=torch.float32)

def relation_endpoints(world,anchor):
    """Observable syntactic adjacency only; no semantic role is assigned."""
    return {a.pred:a.args[1] for a in world.facts
            if len(a.args)>=2 and a.args[0]==anchor and
            world.entities.get(a.args[1])=='item' and
            world.entities.get(a.args[0])=='item'}

def read_probe(obs,anchor):
    """Read *measured* before/after difference, never infer counterfactuals."""
    request=obs.request
    if len(request.context)!=3 or any(x not in (0,1) for x in request.context):
        raise ValueError('invalid 3-bit context')
    if obs.before.entities!=obs.after.entities:raise ValueError('probe changed entity schema')
    links=relation_endpoints(obs.before,anchor)
    if request.relation not in links:raise ValueError('probe relation is not anchored in observed world')
    flags={Atom(f'ctx_{i}',(anchor,)) for i,x in enumerate(request.context) if x}
    actual={a for a in obs.before.facts if a.pred.startswith('ctx_')}
    if actual!=flags:raise ValueError('probe context does not match observed before state')
    added=obs.after.facts-obs.before.facts
    removed=obs.before.facts-obs.after.facts
    expected=Atom('probe_response',(links[request.relation],))
    if removed or not added.issubset({expected}):
        raise ValueError('probe outcome has unexpected state edits')
    return CONTEXTS.index(tuple(request.context)),int(expected in added)

class BehavioralSession:
    """No simulator dependency. Source traces and target measurements are data."""
    def __init__(self,model,source_demo,source_observations,target,action,
                 min_observations=2):
        if not action.args or not source_demo.action.args:
            raise ValueError('anchor action required')
        self.model=model
        self.demo=source_demo
        self.target=target.copy()
        self.action=action
        self.anchor=action.args[0]
        self.min_observations=min_observations
        self.target_evidence=defaultdict(dict)
        self.source_profiles=defaultdict(dict)
        base_source={a for a in source_demo.before.facts if not a.pred.startswith('ctx_')}
        for obs in source_observations:
            if obs.before.entities!=source_demo.before.entities or {a for a in obs.before.facts if not a.pred.startswith('ctx_')}!=base_source:
                raise ValueError('source probe world differs from demonstration')
            idx,result=read_probe(obs,source_demo.action.args[0])
            key=obs.request.relation
            if idx in self.source_profiles[key] and self.source_profiles[key][idx]!=result:
                raise ValueError('conflicting source observations')
            self.source_profiles[key][idx]=result
        if not self.source_profiles or any(set(v)!=set(range(8)) for v in self.source_profiles.values()):
            raise ValueError('source profiles need all eight measured contexts')
        if len(action.args)!=len(source_demo.action.args) or action.name!=source_demo.action.name:
            raise ValueError('source and target action schemas differ')
        edits=observed_changes(source_demo)
        positive=[atom for atom,sign in edits if sign>0 and atom.pred=='lit' and len(atom.args)==1]
        if len(positive)!=1:raise ValueError('source needs one observed lit effect')
        endpoints=relation_endpoints(source_demo.before,source_demo.action.args[0])
        matching=[pred for pred,end in endpoints.items() if end==positive[0].args[0]]
        if len(matching)!=1:raise ValueError('source effect endpoint must identify one link')
        self.source_main=matching[0]
        if self.source_main not in self.source_profiles:raise ValueError('source main lacks experiments')
        self.target_links=relation_endpoints(target,self.anchor)
        if len(self.target_links)!=len(self.source_profiles):
            raise ValueError('number of candidate relations differs between worlds')
        self.probe_history=[]
    def update(self,observation):
        base_target={a for a in self.target.facts if not a.pred.startswith('ctx_')}
        if observation.before.entities!=self.target.entities or {a for a in observation.before.facts if not a.pred.startswith('ctx_')}!=base_target:
            raise ValueError('target probe world differs from target state')
        idx,val=read_probe(observation,self.anchor)
        key=observation.request.relation
        if key not in self.target_links:raise ValueError('unknown target relation')
        if idx in self.target_evidence[key] and self.target_evidence[key][idx]!=val:
            raise ValueError('conflicting target observations; repeated noisy results need separate estimator')
        self.target_evidence[key][idx]=val
        self.probe_history.append((key,idx,val))

    def plan(self,available_contexts=CONTEXTS):
        """Select a relation/context by candidate entropy; transparent non-neural policy."""
        allowed={CONTEXTS.index(tuple(b)) for b in available_contexts}
        best=None
        for rel in sorted(self.target_links):
            evidence=self.target_evidence.get(rel,{})
            valid=[src for src,prof in self.source_profiles.items()
                   if all(prof[c]==v for c,v in evidence.items())]
            if not valid:valid=list(self.source_profiles) # falsify a missing known law
            for idx in sorted(allowed-set(evidence)):
                probs=[self.source_profiles[src][idx] for src in valid]
                p=sum(probs)/len(probs)
                entropy=-(p*math.log2(p)+(1-p)*math.log2(1-p)) if 0<p<1 else 0.
                # Keep each relation observed at least twice, then discriminate.
                deficit=max(0,self.min_observations-len(evidence))
                score=entropy+1.1*(deficit>0)+.03/(1+len(evidence))
                candidate=(score,rel,idx)
                if best is None or candidate>best:best=candidate
        return ProbeRequest(best[1],CONTEXTS[best[2]]) if best else None

    @torch.no_grad()
    def decision(self,probability_threshold=.57,margin=.025):
        self.model.eval()
        main=self.source_profiles[self.source_main]
        candidates=[]
        for rel in sorted(self.target_links):
            evidence=self.target_evidence.get(rel,{})
            if len(evidence)<self.min_observations:
                return SemanticDecision('abstained',None,0.,{'reason':'insufficient_observations'})
            mismatches=sum(main[idx]!=v for idx,v in evidence.items())
            score=float(self.model(pair_features(main,evidence)[None]).sigmoid().item())
            candidates.append((rel,mismatches,score))
        compatible=[(rel,score) for rel,n,score in candidates if n==0]
        if len(compatible)!=1:
            return SemanticDecision('abstained',None,0.,{'reason':
                'no_behavioral_match' if not compatible else 'multiple_behavioral_matches',
                'candidate_count':len(compatible)})
        rel,score=compatible[0]
        runner=max([s for r,n,s in candidates if r!=rel],default=0.)
        if score<probability_threshold or score-runner<margin:
            return SemanticDecision('abstained',None,score,{'reason':'neural_confidence_or_margin'})
        return SemanticDecision('matched',rel,score,{'observed_probes':len(self.probe_history)})

    @torch.no_grad()
    def predict(self,graph_net,context,**kwargs):
        """Target outcome is held out; only source measurements determine the gate."""
        dec=self.decision()
        if dec.status!='matched':
            return VerifiedTransfer('abstained',self.target.copy(),(),dec.confidence,dec.diagnostic)
        if tuple(context) not in CONTEXTS:raise ValueError('invalid context')
        declared={Atom(f'ctx_{i}',(self.anchor,)) for i,b in enumerate(context) if b}
        actual={a for a in self.target.facts if a.pred.startswith('ctx_')}
        if actual!=declared:
            return VerifiedTransfer('abstained',self.target.copy(),(),0.,{'reason':'context_state_mismatch'})
        index=CONTEXTS.index(tuple(context))
        if self.source_profiles[self.source_main][index]==0:
            return VerifiedTransfer('unchanged',self.target.copy(),(),dec.confidence,
                                    {'reason':'measured_source_gate_off'})
        # Normalize ONLY the verified link name, not a hidden truth mapping.
        normalized={Atom(self.source_main,a.args) if a.pred==dec.relation and len(a.args)>=2
                    else a for a in self.target.facts}
        res=neural_graph_predict(graph_net,self.demo,self.target.with_facts(normalized),self.action,**kwargs)
        if res.status!='predicted':
            return VerifiedTransfer('abstained',self.target.copy(),(),min(dec.confidence,res.confidence),
                                    {'reason':'graph_transfer_rejected','graph_status':res.status})
        facts=set(self.target.facts)
        for atom,sign in res.changes:
            if sign>0:facts.add(atom)
            else:facts.discard(atom)
        return VerifiedTransfer('predicted',self.target.with_facts(facts),res.changes,
            min(dec.confidence,res.confidence),{'relation_found_via':'measured_interventions',
                                                 'target_probes':len(self.probe_history)})

def load(path='checkpoints/twm_v410_behavior.pt'):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    if checkpoint.get('version')!='v410' or checkpoint.get('features')!=INPUT_DIM:
        raise ValueError('wrong behavioral checkpoint')
    model=BehavioralCorrespondenceNet(checkpoint['hidden'])
    model.load_state_dict(checkpoint['state_dict']);model.eval()
    return model
