"""Structured candidate addressing; reference engine is TRAIN/EVAL ONLY.

IMPORTANT distinction: the adapter looks up atomic relation membership for each
candidate tuple. It does NOT evaluate conjunction or resource feasibility in
inference. The neural model must predict candidate edits itself. The law
specifies effect *roles*, not concrete effect *entity IDs*.
"""
from dataclasses import dataclass, replace
import numpy as np
import torch

ROLE=('actor','u','v')
MODES=('transfer','consume','produce')
PAIR_ROLES=(('actor','u'),('actor','v'),('u','v'),('v','u'))
PREDICATES={
 'rooms':('holds','near','fits','links','opened'),
 'factory':('feeds','powered','couples','signals','active'),
 'warehouse':('owns','adjacent','routes','tracks','delivered'),
 'magic':('attunes','resonates','binds','charges','awakened'),
 'biology':('hosts','signals','reacts','transmits','activated'),
 'opaque':('g93','m42','t17','a85','s39'),
}

@dataclass(frozen=True)
class Clause:
    predicate:str
    left:str
    right:str
    required:bool=True

@dataclass(frozen=True)
class Law:
    clauses:tuple
    mode:str
    amount:int
    effect_predicate:str
    relation_add:bool
    reverse_effect:bool=False

@dataclass(frozen=True)
class State:
    entities:tuple
    facts:frozenset
    stocks:tuple
    capacities:tuple

@dataclass(frozen=True)
class Case:
    domain:str
    actor:str
    state:State
    law:Law


def validate(case):
    s=case.state; l=case.law
    if l.mode not in MODES or not isinstance(l.amount,int) or l.amount<1:
        raise ValueError('Unsupported numerical rule')
    if len(l.clauses)<2 or len(l.clauses)>4:
        raise ValueError('Only 2-4 conjunction clauses')
    if any(cl.left not in ROLE or cl.right not in ROLE or not isinstance(cl.required,bool) for cl in l.clauses):
        raise ValueError('Only actor/u/v Boolean literals')
    if len(s.stocks)!=len(s.entities) or len(s.capacities)!=len(s.entities) or len(set(s.entities))!=len(s.entities):
        raise ValueError('Invalid world')
    if case.actor in s.entities:raise ValueError('Actor must be external to entity candidates')
    if any(not isinstance(q,int) or q<0 for q in s.stocks+s.capacities):raise ValueError('Invalid resource')
    if any(q>c for q,c in zip(s.stocks,s.capacities)):raise ValueError('Initial resource exceeds capacity')

def candidates(case):
    return tuple((u,v) for u in case.state.entities for v in case.state.entities if u!=v)

def atom(cl,actor,u,v):
    m={'actor':actor,'u':u,'v':v}
    return cl.predicate,m[cl.left],m[cl.right]

def effect_fact(case,u,v):
    l=case.law
    return (l.effect_predicate, v, u) if l.reverse_effect else (l.effect_predicate,u,v)

def encode_pairs(case, pairs=None):
    """Pure syntactic candidate features; NO guard evaluation, NO oracle."""
    validate(case)
    s=case.state;l=case.law
    pairs=candidates(case) if pairs is None else tuple(pairs)
    pos={e:i for i,e in enumerate(s.entities)}
    cond=np.zeros((len(pairs),4,2),np.float32)
    masks=np.zeros((len(pairs),4),np.float32)
    extra=np.zeros((len(pairs),11),np.float32)
    mode=[float(l.mode==x) for x in MODES]
    for i,(u,v) in enumerate(pairs):
        for j,cl in enumerate(l.clauses):
            cond[i,j]=[float(atom(cl,case.actor,u,v) in s.facts),float(cl.required)]
            masks[i,j]=1
        a,b=pos[u],pos[v]
        extra[i]=[s.stocks[a]/12.,s.stocks[b]/12.,s.capacities[a]/12.,s.capacities[b]/12.,l.amount/12.,
                  *mode,float(l.relation_add),float(l.reverse_effect),float(effect_fact(case,u,v) in s.facts)]
    return cond,masks,extra,pairs

# Reference code ONLY for supervision and independent evaluation.
def reference_pair(case,u,v):
    l=case.law;s=case.state
    p={e:i for i,e in enumerate(s.entities)}; a,b=p[u],p[v]; n=l.amount
    satisfied=all((atom(cl,case.actor,u,v) in s.facts)==cl.required for cl in l.clauses)
    allowed=(l.mode=='produce' or s.stocks[a]>=n) and (l.mode=='consume' or s.stocks[b]+n<=s.capacities[b])
    yes=bool(satisfied and allowed)
    return (int(yes), (1 if l.relation_add else 2) if yes else 0,
            1 if yes and l.mode in ('transfer','consume') else 0,
            2 if yes and l.mode in ('transfer','produce') else 0)

def reference_transition(case):
    """Training/eval oracle. NEVER call during prediction."""
    validate(case)
    s=case.state; l=case.law
    p={e:i for i,e in enumerate(s.entities)}
    vals=list(s.stocks);facts=set(s.facts);accepted=False
    for u,v in candidates(case):
        yes,rel,du,dv=reference_pair(case,u,v)
        if not yes: continue
        accepted=True
        f=effect_fact(case,u,v)
        if rel==1:facts.add(f)
        else:facts.discard(f)
        vals[p[u]] += (0,-l.amount,l.amount)[du]
        vals[p[v]] += (0,-l.amount,l.amount)[dv]
    return State(s.entities,frozenset(facts),tuple(vals),s.capacities),accepted

def predict(model,case, max_pairs=3000):
    """Neural decisions for all candidate changes. No semantic repair/filter.

    Writing predicted edits at the candidate's addresses is infrastructure,
    not a reference transition. Even mutually inconsistent model outputs are
    written as-is and counted as errors.
    """
    cond,mask,extra,pairs=encode_pairs(case)
    if len(pairs)>max_pairs:raise ValueError('Candidate budget exceeded; incomplete result forbidden')
    with torch.no_grad():
        out=model.predict(torch.from_numpy(cond),torch.from_numpy(mask),torch.from_numpy(extra))
    facts=set(case.state.facts); vals=list(case.state.stocks)
    pos={e:i for i,e in enumerate(case.state.entities)}
    accepted=False
    for (u,v),(event,rel,du,dv) in zip(pairs,out):
        accepted |= bool(event)
        f=effect_fact(case,u,v)
        if rel==1:facts.add(f)
        elif rel==2:facts.discard(f)
        vals[pos[u]]+=(0,-case.law.amount,case.law.amount)[du]
        vals[pos[v]]+=(0,-case.law.amount,case.law.amount)[dv]
    return State(case.state.entities,frozenset(facts),tuple(vals),case.state.capacities),accepted


def random_case(rng,domain='rooms',n=6,amount=None,max_amount=3,clauses=None,kind=None):
    """Generate hard negative worlds with a single planted candidate pair.

    kind='yes', 'clause', 'resource'; reference engine checks incidental other
    matches and the balanced-world sampler rejects unintended outcomes.
    """
    names=PREDICATES[domain]
    actor=f'{domain}_actor_{int(rng.integers(10**9))}'
    entities=tuple(f'{domain}_obj_{i}_{int(rng.integers(10**9))}' for i in range(n))
    ia,ib=rng.choice(n,2,replace=False);u,v=entities[int(ia)],entities[int(ib)]
    c=int(clauses if clauses is not None else rng.integers(2,5))
    patterns=rng.choice(4,size=c,replace=False)
    laws=[]
    for j,k in enumerate(patterns):
        left,right=PAIR_ROLES[int(k)]
        laws.append(Clause(names[int(k)],left,right,bool(rng.random()<.8)))
    facts=set()
    # Add unrelated facts independent of the planted bindings.
    others=[actor]+list(entities)
    for _ in range(n*3):
        left,right=rng.choice(others,size=2,replace=False)
        facts.add((names[int(rng.integers(5))],str(left),str(right)))
    for cl in laws:
        f=atom(cl,actor,u,v)
        if cl.required:facts.add(f)
        else:facts.discard(f)
    if kind=='clause':
        cl=laws[int(rng.integers(len(laws)))]
        f=atom(cl,actor,u,v)
        if cl.required:facts.discard(f)
        else:facts.add(f)
    amt=int(amount if amount is not None else rng.integers(1,max_amount+1))
    caps=[int(rng.integers(max(6,amt+1),max(13,amt+5))) for _ in entities]
    stocks=[int(rng.integers(cap+1)) for cap in caps]
    mode=MODES[int(rng.integers(3))]
    # Distinguish boundaries from conditions; no decoder uses this generator.
    if mode in ('transfer','consume'):
        stocks[int(ia)]=int(rng.integers(amt,min(caps[int(ia)],amt+4)+1)) if caps[int(ia)]>=amt else caps[int(ia)]
    if mode in ('transfer','produce'):
        stocks[int(ib)]=int(rng.integers(max(0,caps[int(ib)]-amt-3),caps[int(ib)]-amt+1)) if caps[int(ib)]>=amt else 0
    if kind=='resource':
        if mode in ('transfer','consume'):
            stocks[int(ia)]=min(caps[int(ia)],amt-1)
        else:
            stocks[int(ib)]=min(caps[int(ib)],caps[int(ib)]-amt+1)
    relation_add=bool(rng.integers(2));reverse_effect=bool(rng.integers(2))
    law=Law(tuple(laws),mode,amt,names[-1],relation_add,reverse_effect)
    f=(names[-1],v,u) if reverse_effect else (names[-1],u,v)
    if rng.random()<.5:facts.add(f)
    return Case(domain,actor,State(entities,frozenset(facts),tuple(stocks),tuple(caps)),law)


def world_dataset(seed,count,domain='rooms',n=6,max_amount=3,amount=None,clauses=None):
    rng=np.random.default_rng(seed)
    result=[]; counts={'yes':0,'no':0}; attempts=0
    while len(result)<count and attempts<count*1000:
        attempts+=1
        want='yes' if counts['yes']<count//2 else 'no'
        kind='yes' if want=='yes' else ('clause' if attempts%2 else 'resource')
        c=random_case(rng,domain,n,amount,max_amount,clauses,kind)
        positives=sum(reference_pair(c,u,v)[0] for u,v in candidates(c))
        if (want=='yes' and positives!=1) or (want=='no' and positives!=0):continue
        result.append(c);counts[want]+=1
    if len(result)<count:raise RuntimeError(f'Failed to generate {count}: {counts}')
    rng.shuffle(result)
    return result


def diagnostic_truth(case):
    return tuple((u,v,reference_pair(case,u,v)) for u,v in candidates(case))
