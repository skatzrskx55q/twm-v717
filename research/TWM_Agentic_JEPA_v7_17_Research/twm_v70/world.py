"""Toy fact worlds; symbolic syntax lookup, independent oracle only for labels."""
from dataclasses import dataclass
from typing import Tuple
import numpy as np
import torch

@dataclass(frozen=True)
class Atom:
    predicate: str
    left: str  # actor, x, y
    right: str
    required: bool = True

@dataclass(frozen=True)
class Rule:
    conditions: Tuple[Atom,...]
    effect_predicate: str
    add: bool

@dataclass(frozen=True)
class World:
    actor: str
    entities: Tuple[str,...]
    facts: frozenset
    rule: Rule
    domain: str

ROLES = [('actor','x'),('x','y'),('actor','y'),('y','x')]
DOMAINS = {
 'rooms': ('holds','fits','near','adjacent','opened'),
 'warehouse': ('carries','routed','reachable','reserved','delivered'),
 'factory': ('feeds','connects','powered','enabled','working'),
 'magic': ('binds','resonates','attunes','marks','activated'),
 'biology': ('hosts','catalyzes','signals','shares','expressed'),
 'novel_symbols': ('px_71','qz_08','mx_33','lz_19','rr_98'),
}

def resolve(role, actor,x,y):
    return {'actor':actor,'x':x,'y':y}[role]

def validate_world(world):
    if not (1 <= len(world.rule.conditions) <= 4):
        raise ValueError('v7.0 supports 1-4 atomic conditions, not zero/5+ conditions')
    for atom in world.rule.conditions:
        if atom.left not in ('actor','x','y') or atom.right not in ('actor','x','y'):
            raise ValueError('v7.0 cannot bind additional variables outside actor,x,y')
        if not isinstance(atom.required,bool):
            raise TypeError('v7.0 supports Boolean requirements, not numeric/ternary clauses')
    if not isinstance(world.rule.add,bool):
        raise TypeError('v7.0 supports add/remove effects only')


def inputs_for_binding(world, x, y, distractor=False):
    cond = np.zeros((4,2), dtype=np.float32)
    mask = np.zeros((4,), dtype=np.float32)
    for i,a in enumerate(world.rule.conditions):
        lhs = resolve(a.left,world.actor,x,y)
        rhs = resolve(a.right,world.actor,x,y)
        cond[i] = [float((a.predicate,lhs,rhs) in world.facts),float(a.required)]
        mask[i] = 1.
    key = (world.rule.effect_predicate,x,y)
    # extra: effect add vs remove, candidate target (0 for distractor), prior presence
    extra = np.array([float(world.rule.add),float(not distractor),float(key in world.facts)],dtype=np.float32)
    return cond,mask,extra,key

def oracle(world):
    """Independent evaluation/training teacher, never invoked in neural inference."""
    nxt = set(world.facts)
    for x in world.entities:
        for y in world.entities:
            if x == y: continue
            good = True
            for a in world.rule.conditions:
                key=(a.predicate,resolve(a.left,world.actor,x,y),resolve(a.right,world.actor,x,y))
                if (key in world.facts) != a.required:
                    good=False
                    break
            if good:
                key=(world.rule.effect_predicate,x,y)
                if world.rule.add: nxt.add(key)
                else: nxt.discard(key)
    return frozenset(nxt)

def predict_world(model, world):
    """Prediction uses only neural edit classification, never the oracle.

    The grammar *syntactically* enumerates effect address candidates from the
    supplied rule. This limitation is disclosed, not hidden behind accuracy.
    """
    validate_world(world)
    inputs=[]; keys=[]
    for x in world.entities:
        for y in world.entities:
            if x==y:continue
            a,m,e,k=inputs_for_binding(world,x,y)
            inputs.append((a,m,e));keys.append(k)
    if not inputs:return world.facts
    cond=torch.tensor(np.stack([i[0] for i in inputs]))
    masks=torch.tensor(np.stack([i[1] for i in inputs]))
    extras=torch.tensor(np.stack([i[2] for i in inputs]))
    edits=model.predict(cond,masks,extras).tolist()
    nxt=set(world.facts)
    for key,edit in zip(keys,edits):
        if edit==1: nxt.add(key)
        elif edit==2: nxt.discard(key)
    return frozenset(nxt)

def sample_world(seed,domain='rooms',n=6,num_conditions=3,negated=True,density=0.38,force_positive=True):
    if not 1 <= num_conditions <= 4:
        raise ValueError("v7.0 rule supports 1-4 conditions")
    rng=np.random.default_rng(seed)
    preds=DOMAINS[domain]
    actor=f'{domain}_actor_{seed}'
    entities=tuple(f'{domain}_entity_{seed}_{i}' for i in range(n))
    role_idx=rng.choice(len(ROLES),size=num_conditions,replace=False)
    conditions=[]
    for k,j in enumerate(role_idx):
        roles=ROLES[int(j)]
        required=bool(rng.random()>0.3) if negated else True
        conditions.append(Atom(preds[k],*roles,required))
    rule=Rule(tuple(conditions),preds[-1],bool(rng.integers(0,2)))
    facts=set()
    all_objects=(actor,*entities)
    for p in preds:
        for u in all_objects:
            for v in all_objects:
                if u != v and rng.random()<density:
                    facts.add((p,u,v))
    # Raise positive coverage by forcing one binding to satisfy all conditions.
    if force_positive and rng.random()<0.7 and n>=2:
        x,y=rng.choice(entities,size=2,replace=False)
        for a in conditions:
            key=(a.predicate,resolve(a.left,actor,x,y),resolve(a.right,actor,x,y))
            if a.required:facts.add(key)
            else:facts.discard(key)
    return World(actor,entities,frozenset(facts),rule,domain)
