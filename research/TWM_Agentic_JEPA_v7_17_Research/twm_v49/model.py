"""Inference-only relational signature alignment plus existing neural transition.

Reads only source demonstration, target world, and the named action.
No simulation truth maps, target effects, or synthetic generators are imported.
Relation strings are never fed to learned layers: only observable topology,
argument roles, and declared entity types are used.
"""
from dataclasses import dataclass
from collections import defaultdict,deque
import math
import torch
from torch import nn
from twm.schema import Atom,World
from twm_v48.model import load as load_graph
from twm_v47.model import transition_predict as graph_predict,InputContractError
from twm_v46.model import TransitionPrediction, observed_changes

DIM=28

def _relations(world):
    d=defaultdict(list)
    for a in world.facts:
        if len(a.args)>=2:d[(a.pred,len(a.args))].append(a)
    return d

def _distances(world,action):
    # Directed traversal through declared item-to-item links; this is a
    # generic observational topological feature, not a causal rule evaluator.
    edges=defaultdict(set)
    degrees=defaultdict(int)
    for a in world.facts:
        for u in a.args:degrees[u]+=1
        if len(a.args)<2:continue
        src=a.args[0]
        for v in a.args[1:]:
            if world.entities[src]==world.entities[v] and src!=v:
                edges[src].add(v)
    dist={s:0 for s in action.args};q=deque(dist)
    while q:
        u=q.popleft()
        for v in edges[u]:
            if v not in dist:
                dist[v]=dist[u]+1;q.append(v)
    return dist,degrees

def signatures(world,action):
    """Opaque-name-free descriptor of each observed relation/arity signature."""
    rel=_relations(world);dist,degrees=_distances(world,action)
    result={}
    for key,atoms in rel.items():
        arity=key[1]; rows=[]
        for a in atoms:
            byrole=[]
            for j in range(4):
                if j<arity:
                    obj=a.args[j];d=dist.get(obj,24)
                    byrole.extend([min(d,24)/24.,float(world.entities[obj]=='item'),
                                   min(degrees[obj],12)/12.])
                else:byrole.extend([0.,0.,0.])
            rows.append(byrole)
        means=[sum(row[j] for row in rows)/len(rows) for j in range(12)]
        mins=[min(row[j] for row in rows) for j in (0,3,6,9)]
        maxes=[max(row[j] for row in rows) for j in (0,3,6,9)]
        result[key]=torch.tensor([
            arity/4.,min(len(atoms),32)/32.,
            float(arity==2),float(arity==3),float(arity==4),
            min(len(world.entities),64)/64.,
            min(sum(1 for v in world.entities.values() if v=='item'),64)/64.,
            float(any(x in a.args for a in atoms for x in action.args)),
            *means,*mins,*maxes],dtype=torch.float32)
    return result


def pair_features(a,b):
    # 2*DIM dimensional, invariant to predicate and entity spellings.
    return torch.cat([torch.abs(a-b),a*b],-1)

class RelationCorrespondenceNet(nn.Module):
    def __init__(self,hidden=64):
        super().__init__();self.hidden=hidden
        self.net=nn.Sequential(nn.Linear(2*DIM,hidden),nn.GELU(),
                               nn.Linear(hidden,hidden//2),nn.GELU(),
                               nn.Linear(hidden//2,1))
    def forward(self,x):return self.net(x).squeeze(-1)

@dataclass
class RelationDecision:
    mapping: dict
    unresolved: tuple
    confidence: float

@torch.no_grad()
def infer_correspondence(model,source,source_action,target,target_action,
                         score_threshold=.54,margin=.075):
    model.eval()
    source_sig=signatures(source,source_action)
    target_sig=signatures(target,target_action)
    if not source_sig:return RelationDecision({},(),1.)
    source_keys=list(sorted(source_sig));target_keys=list(sorted(target_sig))
    # No relation name is compared between worlds; source/target feature
    # arity must agree, and multiple candidates require a clear winner.
    logits={}
    for sk in source_keys:
        eligible=[tk for tk in target_keys if sk[1]==tk[1]]
        if not eligible:continue
        x=torch.stack([pair_features(source_sig[sk],target_sig[tk]) for tk in eligible])
        pred=model(x).sigmoid()
        for tk,v in zip(eligible,pred):logits[sk,tk]=float(v)
    accepted={};uncertain=[];confidence=[]
    for sk in source_keys:
        candidates=sorted([(val,tk) for (s,tk),val in logits.items() if s==sk],reverse=True)
        if not candidates:uncertain.append(sk);continue
        best,tk=candidates[0];runner=candidates[1][0] if len(candidates)>1 else 0.
        # Also demand that the target relation has an unambiguous source.
        inverse=sorted([val for (s,t),val in logits.items() if t==tk],reverse=True)
        inverse_gap=best-(inverse[1] if len(inverse)>1 else 0.)
        if best>=score_threshold and best-runner>=margin and inverse_gap>=margin:
            accepted[sk]=tk;confidence.append(best)
        else:uncertain.append(sk)
    return RelationDecision(accepted,tuple(uncertain),min(confidence) if confidence else 0.)

def _required_source_relations(demo):
    """Observed path between action anchor and an edited entity.

    Syntax-only graph traversal in the demonstrated *before* state. If two
    shortest routes exist, include BOTH paths instead of arbitrarily choosing.
    """
    src=demo.before;edges=defaultdict(list);rev=defaultdict(list)
    for a in src.facts:
        if len(a.args)<2:continue
        for v in a.args[1:]:
            if src.entities[a.args[0]]==src.entities[v] and v!=a.args[0]:
                key=(a.pred,len(a.args));edges[a.args[0]].append((v,key));rev[v].append((a.args[0],key))
    roots=set(demo.action.args);d={s:0 for s in roots};q=deque(roots)
    while q:
        u=q.popleft()
        for v,_ in edges[u]:
            if v not in d:d[v]=d[u]+1;q.append(v)
    wanted={v for a,_ in observed_changes(demo) for v in a.args if v in d}
    required=set();seen=set(wanted);q=deque(wanted)
    while q:
        v=q.popleft()
        if d[v]==0:continue
        for u,key in rev[v]:
            if u in d and d[u]==d[v]-1:
                required.add(key)
                if u not in seen:seen.add(u);q.append(u)
    return required

@dataclass
class RelationalTransfer:
    status: str
    world: World
    changes: tuple
    confidence: float
    diagnostics: dict

@torch.no_grad()
def transition_predict(relation_net,graph_net,demo,target,action,
                       score_threshold=.54,margin=.075,**kwargs):
    try:
        if demo.action.name!=action.name or len(demo.action.args)!=len(action.args):
            raise InputContractError('action roles or name differ')
        from twm.schema import validate_world
        validate_world(demo.before,demo.action);validate_world(demo.after)
        validate_world(target,action)
        if demo.before.entities!=demo.after.entities:
            raise InputContractError('demonstration entity sets changed')
    except (InputContractError,ValueError) as exc:
        return RelationalTransfer('abstained',target.copy(),(),0.,{'reason':'invalid_input','detail':str(exc)})
    relation=infer_correspondence(relation_net,demo.before,demo.action,target,action,
                                  score_threshold=score_threshold,margin=margin)
    required=_required_source_relations(demo)
    missing=required-set(relation.mapping)
    if missing:
        return RelationalTransfer('abstained',target.copy(),(),0.,
             {'reason':'unresolved_relation_alignment','missing_count':len(missing),
              'matched_count':len(relation.mapping)})
    reverse={target_key:source_key for source_key,target_key in relation.mapping.items()}
    rewritten=set()
    for a in target.facts:
        sk=reverse.get((a.pred,len(a.args)))
        if sk is not None:rewritten.add(Atom(sk[0],a.args))
        else:rewritten.add(a)
    normalized=target.with_facts(rewritten)
    gp=graph_predict(graph_net,demo,normalized,action,**kwargs)
    # Transform non-effect structural facts back to *original* target names.
    # Changes are outcome predicates copied from observed demonstration.
    output=set(target.facts)
    for atom,sign in gp.changes:
        if sign>0:output.add(atom)
        else:output.discard(atom)
    if gp.status!='predicted':return RelationalTransfer(gp.status,target.copy(),(),gp.confidence,
              {**gp.diagnostics,'relation_matched':len(relation.mapping)})
    return RelationalTransfer('predicted',target.with_facts(output),gp.changes,
            min(gp.confidence,relation.confidence),
            {**gp.diagnostics,'relation_matched':len(relation.mapping)})

def load(relation_weights='checkpoints/twm_v49_relation.pt',
         graph_weights='checkpoints/twm_v46_graph.pt',hops=18):
    model=RelationCorrespondenceNet()
    payload=torch.load(relation_weights,map_location='cpu',weights_only=True)
    if payload['version']!='twm_v49' or payload['features']!=DIM:
        raise ValueError('unsupported relation checkpoint')
    model.load_state_dict(payload['state_dict']);model.eval()
    return model,load_graph(graph_weights,hops=hops)
