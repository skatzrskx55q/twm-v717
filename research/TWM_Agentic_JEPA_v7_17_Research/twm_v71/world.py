"""v7.1 unified typed state; a strict *training-only* reference teacher.

The parser binds explicit actor/x/y and fetches atomic facts and raw numerical
values. It does not evaluate guards at prediction time. Effects are decided by
learned heads; the decoder merely writes their literal predicted deltas.
"""
from dataclasses import dataclass
import numpy as np
import torch

@dataclass(frozen=True)
class Clause:
    predicate: str
    left: str
    right: str
    required: bool = True

@dataclass(frozen=True)
class Law:
    conditions: tuple
    mode: str                  # transfer, consume, produce
    effect_predicate: str
    relation_add: bool
    amount: int

@dataclass(frozen=True)
class State:
    entities: tuple
    facts: frozenset
    stocks: tuple              # integer values, same order as entities
    capacities: tuple          # fixed integer limits

@dataclass(frozen=True)
class Case:
    domain: str
    actor: str
    x: str
    y: str
    state: State
    law: Law

MODES=('transfer','consume','produce')
ROLE=('actor','x','y')
NAMES={
  'rooms':('holds','fits','near','reachable','opened'),
  'factory':('feeds','connects','powered','enabled','active'),
  'warehouse':('owns','routes','adjacent','handles','delivered'),
  'magic':('attunes','resonates','bound','blessed','activated'),
  'biology':('hosts','signals','catalyzes','shares','changed'),
  'unseen_opaque':('g93','m42','t17','a85','s39')
}

def validate(case):
    if case.law.mode not in MODES: raise ValueError('Unsupported numeric mode')
    if not 1 <= len(case.law.conditions) <= 4: raise ValueError('Supports 1-4 conjunctive clauses')
    if not isinstance(case.law.amount,int) or case.law.amount <= 0: raise ValueError('Positive integer amount required')
    for a in case.law.conditions:
        if a.left not in ROLE or a.right not in ROLE or not isinstance(a.required,bool):
            raise ValueError('Only actor,x,y Boolean clauses')
    if case.x not in case.state.entities or case.y not in case.state.entities or case.x==case.y:
        raise ValueError('Distinct bound entities required')
    if len(case.state.entities)!=len(case.state.stocks) or len(case.state.entities)!=len(case.state.capacities):
        raise ValueError('Invalid entity state shape')

def binding(case,r):
    return {'actor':case.actor,'x':case.x,'y':case.y}[r]

def encode(case):
    validate(case)
    cond=np.zeros((4,2),dtype=np.float32)
    mask=np.zeros(4,dtype=np.float32)
    for i,a in enumerate(case.law.conditions):
        p=(a.predicate,binding(case,a.left),binding(case,a.right))
        cond[i]=[float(p in case.state.facts),float(a.required)];mask[i]=1
    ix=case.state.entities.index(case.x); iy=case.state.entities.index(case.y)
    qx,qy=case.state.stocks[ix],case.state.stocks[iy]
    cx,cy=case.state.capacities[ix],case.state.capacities[iy]
    mode=np.zeros(3,dtype=np.float32);mode[MODES.index(case.law.mode)]=1
    extra=np.array([qx/12.,qy/12.,cx/12.,cy/12.,case.law.amount/12.,
                    *mode, float(case.law.relation_add),
                    float((case.law.effect_predicate,case.x,case.y) in case.state.facts)],dtype=np.float32)
    return cond,mask,extra

def oracle(case):
    """REFERENCE ONLY: labels and metrics; never used by neural inference."""
    validate(case)
    ix=case.state.entities.index(case.x);iy=case.state.entities.index(case.y)
    n=case.law.amount
    fits=all(((a.predicate,binding(case,a.left),binding(case,a.right)) in case.state.facts)==a.required for a in case.law.conditions)
    s=list(case.state.stocks)
    mode=case.law.mode
    enough=(s[ix]>=n) if mode in ('transfer','consume') else True
    room=(s[iy]+n<=case.state.capacities[iy]) if mode in ('transfer','produce') else True
    accepted=bool(fits and enough and room)
    f=set(case.state.facts)
    if accepted:
        if mode in ('transfer','consume'):s[ix]-=n
        if mode in ('transfer','produce'):s[iy]+=n
        t=(case.law.effect_predicate,case.x,case.y)
        if case.law.relation_add:f.add(t)
        else:f.discard(t)
    return State(case.state.entities,frozenset(f),tuple(s),case.state.capacities),accepted

def target(case):
    output,valid=oracle(case)
    relation=(1 if case.law.relation_add else 2) if valid else 0
    mode=case.law.mode
    dx=1 if valid and mode in ('transfer','consume') else 0  # labels 0=0,1=-amount,2=+amount
    dy=2 if valid and mode in ('transfer','produce') else 0
    return [int(valid),relation,dx,dy]

def predict_case(model,case):
    """Only network determines accept/edit/deltas; no oracle, no clip, no repair."""
    cond,mask,extra=encode(case)
    with torch.no_grad():
        result=model.predict(torch.tensor(cond[None]),torch.tensor(mask[None]),torch.tensor(extra[None]))[0]
    event,rel,dx,dy=map(int,result)
    new_facts=set(case.state.facts)
    key=(case.law.effect_predicate,case.x,case.y)
    if rel==1:new_facts.add(key)
    elif rel==2:new_facts.discard(key)
    change=(0,-case.law.amount,case.law.amount)
    vals=list(case.state.stocks)
    ix=case.state.entities.index(case.x);iy=case.state.entities.index(case.y)
    vals[ix]+=change[dx];vals[iy]+=change[dy]
    return State(case.state.entities,frozenset(new_facts),tuple(vals),case.state.capacities),bool(event)

def sample_case(rng, domain='rooms', n=6, max_amount=3, amount=None, max_clauses=3, outcome=None):
    """Generate independent world; outcome balancing implemented by callers."""
    if domain not in NAMES:raise ValueError(domain)
    actor=f'{domain}_actor_{int(rng.integers(999999999))}'
    entities=tuple(f'{domain}_item_{i}_{int(rng.integers(999999))}' for i in range(n))
    i,j=rng.choice(n,size=2,replace=False)
    x,y=entities[i],entities[j]
    preds=NAMES[domain]
    clauses=[];facts=set()
    slots=[('actor','x'),('actor','y'),('x','y'),('y','x')]
    c=int(rng.integers(1,max_clauses+1))
    for k in range(c):
        u,v=slots[k]
        required=bool(rng.random()<.7)
        clauses.append(Clause(preds[k],u,v,required))
        # Random satisfaction, injected explicitly for diverse satisfactions.
        true_presence=(required if rng.random()<.72 else not required)
        key=(preds[k], {'actor':actor,'x':x,'y':y}[u], {'actor':actor,'x':x,'y':y}[v])
        if true_presence:facts.add(key)
    for z in range(n*2):
        u,v=rng.choice(entities,size=2,replace=False)
        facts.add((preds[int(rng.integers(5))],u,v))
    caps=[int(rng.integers(3,11)) for _ in entities]
    stocks=[int(rng.integers(0,cap+1)) for cap in caps]
    amt=int(amount if amount is not None else rng.integers(1,max_amount+1))
    mode=MODES[int(rng.integers(3))]
    # boundary-rich worlds without computing eligibility
    if rng.random()<.5 and mode in ('transfer','consume'):
        stocks[i]=min(caps[i],max(0,amt+int(rng.choice([-1,0,1]))))
    if rng.random()<.5 and mode in ('transfer','produce'):
        stocks[j]=max(0,caps[j]-amt+int(rng.choice([-1,0,1])))
        stocks[j]=min(stocks[j],caps[j])
    rel_add=bool(rng.integers(2))
    t=(preds[-1],x,y)
    if rng.random()<.5:facts.add(t)
    law=Law(tuple(clauses),mode,preds[-1],rel_add,amt)
    return Case(domain,actor,x,y,State(entities,frozenset(facts),tuple(stocks),tuple(caps)),law)

def generate_balanced(seed,count,domain='rooms',n=6,max_amount=3,amount=None,max_clauses=3):
    rng=np.random.default_rng(seed)
    out=[]; tally=[0,0]
    limit=count//2
    tries=0
    while len(out)<count and tries<count*300:
        tries+=1
        c=sample_case(rng,domain,n,max_amount,amount,max_clauses)
        label=target(c)[0]
        desired=limit if label==0 else count-limit
        if tally[label]<desired:
            out.append(c);tally[label]+=1
    if len(out)!=count:raise RuntimeError(f'Cannot balance {count} samples; got {tally}')
    rng.shuffle(out)
    return out
