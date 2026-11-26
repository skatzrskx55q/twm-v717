"""Neural joint binding verifier. No teacher transitions or rule executor are imported.

Literal equality features are syntactic encoding (as in v5.6), not a complete
condition solver. A learned matcher and learned aggregator produce a joint score.
The verifier only proposes; the inherited v5.6 neural transition edits facts.
This stage is O(|role0| * |role1| * clauses * facts); its advantage is to avoid
expensive transition-candidate expansion on low-scoring pairs, not to abolish
quadratic worst-case pair screening.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from twm_v56.pair_world import validate_pair
from twm_v57.retriever import RoleRetriever,role_query,propose_adaptive
from twm_v57.sparse_inference import build_sparse_pair_query
from twm_v56.inference import predict_query

@dataclass
class PairFeatures:
    x: torch.Tensor       # [P, C, S, 10]
    fact_mask: torch.Tensor  # [S]
    bindings: tuple


def pair_features(world,action,bindings):
    rule=validate_pair(world,action)
    pairs=tuple(bindings)
    if not pairs:raise ValueError('At least one pair required for pair_features')
    facts=tuple(sorted(world.facts));s=max(1,len(facts));c=len(rule.conditions)
    x=np.zeros((len(pairs),c,s,10),dtype=np.float32)
    envs=tuple(dict(zip(rule.params+rule.free_vars,action.args+tuple(pair))) for pair in pairs)
    for ci,condition in enumerate(rule.conditions):
        for fi,fact in enumerate(facts):
            x[:,ci,fi,0]=float(condition.pred==fact.pred)
            x[:,ci,fi,1]=float(len(condition.args)==len(fact.args))
            for arg_idx,var in enumerate(condition.args):
                if arg_idx>=4:raise ValueError('Max 4 arguments supported')
                if arg_idx<len(fact.args):
                    x[:,ci,fi,2+arg_idx]=[float(env[var]==fact.args[arg_idx]) for env in envs]
                x[:,ci,fi,6+arg_idx]=1.
    return PairFeatures(torch.from_numpy(x),
        torch.tensor([True]*len(facts) if facts else [False]),pairs)

class PairVerifier(nn.Module):
    def __init__(self,matcher=None,width=32):
        super().__init__()
        self.fact_match=matcher if matcher is not None else RoleRetriever().fact_match
        self.aggregate=nn.Sequential(nn.Linear(7,width),nn.GELU(),
                      nn.Linear(width,width),nn.GELU(),nn.Linear(width,1))

    def evidences(self,query):
        scores=self.fact_match(query.x).squeeze(-1)
        scores=scores.masked_fill(~query.fact_mask[None,None,:],-50.)
        return scores.max(-1).values.sigmoid() # [pairs, clauses]

    @staticmethod
    def evidence_features(evidence):
        return torch.stack((evidence.mean(-1),evidence.min(-1).values,
            evidence.max(-1).values,evidence.std(-1,unbiased=False),
            evidence.prod(-1), (evidence>.5).float().mean(-1),
            torch.full_like(evidence.mean(-1),evidence.shape[-1]/6.)),dim=-1)

    def forward(self,query):
        return self.aggregate(self.evidence_features(self.evidences(query))).squeeze(-1)

    def forward_evidence(self,evidence):
        return self.aggregate(self.evidence_features(evidence)).squeeze(-1)

    def loss_evidence(self,evidence,labels,pos_weight=6.):
        return F.binary_cross_entropy_with_logits(self.forward_evidence(evidence),labels,
                   pos_weight=evidence.new_tensor(pos_weight))


def load_from_v57(v57_retriever):
    import copy
    model=PairVerifier(matcher=copy.deepcopy(v57_retriever.fact_match))
    for p in model.fact_match.parameters():p.requires_grad_(False)
    return model

@torch.no_grad()
def score_pairs(verifier,world,action,bindings,batch_size=256):
    pairs=tuple(bindings)
    if not pairs:return torch.empty(0)
    out=[]
    verifier.eval()
    dev=next(verifier.parameters()).device
    for k in range(0,len(pairs),batch_size):
        q=pair_features(world,action,pairs[k:k+batch_size])
        q=PairFeatures(q.x.to(dev),q.fact_mask.to(dev),q.bindings)
        out.append(verifier(q).cpu())
    return torch.cat(out)

@torch.no_grad()
def select_pairs(verifier,retriever,world,action,*,threshold=0.,max_per_role=32,
                 role_threshold=0.,max_joint_pairs=1600,uncertainty_margin=0.,
                 max_uncertain=0):
    roles, role_logits=propose_adaptive(retriever,world,action,
                       max_per_role=max_per_role,score_threshold=role_threshold)
    all_pairs=tuple(product(*roles))
    if len(all_pairs)>max_joint_pairs:
        raise ValueError('Pair screening capacity exceeded: explicit refusal')
    if not all_pairs:raise ValueError('Empty role candidates')
    joint=score_pairs(verifier,world,action,all_pairs)
    keep=[p for p,z in zip(all_pairs,joint) if float(z)>=threshold]
    uncertain=sum(int(abs(float(z)-threshold)<=uncertainty_margin) for z in joint)
    if uncertainty_margin>0 and uncertain>max_uncertain:
        raise ValueError('Uncertain joint retrieval: explicit abstention')
    # If no positive binding, send one low-score binding to the transition.
    # A no-op is still decided by the neural final-state predictor, NOT here.
    if not keep:
        keep=[all_pairs[int(joint.argmax().item())]]
    return tuple(keep),{'roles':roles,'screened_pairs':len(all_pairs),
         'retained_pairs':len(keep),'joint_above_threshold':sum(float(z)>=threshold for z in joint),
         'near_threshold':uncertain,'min_joint_score':float(joint.min()),
         'max_joint_score':float(joint.max()),'threshold':threshold}

@torch.no_grad()
def predict_verified(transition,retriever,verifier,world,action,**opts):
    selected,info=select_pairs(verifier,retriever,world,action,**opts)
    query=build_sparse_pair_query(world,action,selected)
    new_world,metadata=predict_query(transition,world,query)
    metadata.update(info)
    return new_world,metadata
