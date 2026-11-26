"""Raw relational graph interface (no candidate-pair feature engineering).

Reference world evaluation is imported solely in explicitly named supervised/eval
helpers, never in graph encoding or neural inference. All binary relation facts are
stored as directed adjacency matrices. The actor is node 0; object order is 1..N.
"""
from dataclasses import dataclass
from typing import Tuple
import numpy as np
import torch
from twm_v72.world import Case, State, validate

ROLES = {'actor': 0, 'u': 1, 'v': 2}
MODES = ('transfer','consume','produce')

@dataclass
class GraphInput:
    nodes: torch.Tensor         # [N+1,3]: source resource, capacity, actor bit
    relations: torch.Tensor     # [K,N+1,N+1]: exact atomic presence (unbound)
    clauses: torch.Tensor       # [K,3]: syntactic role numbers + required polarity
    clause_mask: torch.Tensor   # [K]
    effect_edges: torch.Tensor  # [N+1,N+1]
    rule: torch.Tensor          # [8]: amount, modes, add/remove, reverse, 2 unused

    def to(self, device):
        return GraphInput(*(getattr(self,k).to(device) for k in self.__dataclass_fields__))


def encode_graph(case: Case) -> GraphInput:
    """Only normalize resources and index raw facts by predicate equality.

    Neither candidate tuples nor candidate-specific condition truth/legality are
    calculated. The neural network binds law roles to graph nodes internally.
    """
    validate(case)
    s,l=case.state,case.law
    nodes=['__ACTION_ACTOR__',*s.entities]
    loc={case.actor:0,**{v:i+1 for i,v in enumerate(s.entities)}}
    n=len(nodes);count=len(l.clauses)
    resources=np.array([[0.,0.,1.]]+[[q/12.,c/12.,0.] for q,c in zip(s.stocks,s.capacities)],dtype=np.float32)
    adj=np.zeros((4,n,n),np.float32)
    edge=np.zeros((n,n),np.float32)
    wanted={cl.predicate for cl in l.clauses}|{l.effect_predicate}
    facts_by_pred={p:[] for p in wanted}
    for p,u,v in s.facts:
        if p in wanted and u in loc and v in loc:
            facts_by_pred[p].append((loc[u],loc[v]))
    for k,cl in enumerate(l.clauses):
        for u,v in facts_by_pred[cl.predicate]:adj[k,u,v]=1.
    for u,v in facts_by_pred[l.effect_predicate]:edge[u,v]=1.
    clauses=np.zeros((4,3),np.float32);mask=np.zeros((4,),np.float32)
    for k,cl in enumerate(l.clauses):
        clauses[k]=[ROLES[cl.left],ROLES[cl.right],float(cl.required)]
        mask[k]=1.
    rule=np.array([l.amount/12.,*[float(l.mode==m) for m in MODES],float(l.relation_add),float(l.reverse_effect),0.,0.],dtype=np.float32)
    return GraphInput(torch.tensor(resources),torch.tensor(adj),torch.tensor(clauses),torch.tensor(mask),torch.tensor(edge),torch.tensor(rule))


def graph_targets(case):
    """TRAIN/EVAL ONLY: construct oracle pair labels (not used by prediction)."""
    from twm_v72.world import reference_pair
    es=case.state.entities;n=len(es)
    y=torch.zeros((n,n,4),dtype=torch.long)
    for i,u in enumerate(es):
        for j,v in enumerate(es):
            if i!=j:y[i,j]=torch.tensor(reference_pair(case,u,v),dtype=torch.long)
    return y


def predict(model,case,max_nodes=65):
    """Convert neural edge/delta labels into world edits. No oracle, no repair.

    The actor is excluded from the edited state. The initial graph is immutable;
    all predicted effects are committed, even mutually inconsistent ones.
    """
    g=encode_graph(case)
    if len(case.state.entities)>max_nodes:raise ValueError('Object budget exceeded')
    with torch.no_grad():
        predictions=model.predict_graph(g)
    es=case.state.entities;n=len(es);l=case.law;s=case.state
    facts=set(s.facts);stocks=list(s.stocks);accepted=False
    for i in range(n):
        for j in range(n):
            if i==j:continue
            event,rel,du,dv=map(int,predictions[i,j].tolist())
            accepted|=bool(event)
            u,v=es[i],es[j];key=(l.effect_predicate,v,u) if l.reverse_effect else (l.effect_predicate,u,v)
            if rel==1:facts.add(key)
            elif rel==2:facts.discard(key)
            stocks[i]+=(0,-l.amount,l.amount)[du]
            stocks[j]+=(0,-l.amount,l.amount)[dv]
    return State(es,frozenset(facts),tuple(stocks),s.capacities),accepted
