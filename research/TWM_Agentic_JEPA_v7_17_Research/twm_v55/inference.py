"""Runtime features and neural edit predictions, WITHOUT importing a teacher.

Effect predicates/arity are permitted input vocabulary; no grounded effects or
symbolically resolved preconditions ever enter candidate construction. For every
world entity enumerate tuple placements with action participants. For each
(candidate, possible target, declared effect) compute only *individual* equality
flags; the model must learn the conjunction, target applicability and operation.
This is a bounded one-free-variable prototype, not universal relational search.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np
import torch
from twm.schema import Atom
from twm_v54.world import validate
from twm_v54.inference import encode as pointer_encode, collate as pointer_collate

MAX_ATOMS = 4096
MAX_PAIRS = 12000

@dataclass
class Query:
    pointer: object
    atoms: tuple
    targets: tuple
    target_indices: torch.Tensor       # [P]
    atom_indices: torch.Tensor         # [P]
    structural: torch.Tensor           # [P,E,12]
    present: torch.Tensor              # [P,1]
    effects: int


def build_query(world, action, *, max_atoms=MAX_ATOMS, max_pairs=MAX_PAIRS):
    rule = validate(world, action)
    pq = pointer_encode(world, action)
    entities = pq.entities
    spec = tuple(sorted({(a.pred,len(a.args)) for a in rule.additions+rule.removals}))
    if not spec:
        raise ValueError('Need at least one effect signature')
    effect_templates = tuple((a,1.,0.) for a in rule.additions) + tuple((a,0.,1.) for a in rule.removals)
    index={e:i for i,e in enumerate(entities)}
    atom_index={}
    atoms=[]
    pairs=[]
    for target in entities:
        names=tuple(dict.fromkeys((*action.args,target)))
        for pred,arity in spec:
            for arguments in product(names,repeat=arity):
                atom=Atom(pred, arguments)
                i=atom_index.get(atom)
                if i is None:
                    i=len(atoms)
                    atoms.append(atom)
                    atom_index[atom]=i
                    if len(atoms)>max_atoms: raise ValueError('Candidate atom capacity exceeded')
                pairs.append((index[target],i))
                if len(pairs)>max_pairs: raise ValueError('Candidate pair capacity exceeded')
    # No provided list of effect addresses. Every possible target pairing with
    # a signature-compatible atom is considered, including many near misses.
    x=np.zeros((len(pairs),len(effect_templates),12),dtype=np.float32)
    present=np.zeros((len(pairs),1),dtype=np.float32)
    arg_map=dict(zip(rule.params,action.args))
    for row,(tid,aid) in enumerate(pairs):
        atom=atoms[aid]
        present[row,0]=float(atom in world.facts)
        for e,(pattern,add,remove) in enumerate(effect_templates):
            x[row,e,0]=float(atom.pred==pattern.pred)
            x[row,e,1]=float(len(atom.args)==len(pattern.args))
            for j,v in enumerate(pattern.args):
                if j < len(atom.args):
                    target_val=entities[tid] if v==rule.free_var else arg_map[v]
                    x[row,e,2+j]=float(atom.args[j]==target_val)
                    x[row,e,6+j]=1.
            x[row,e,10]=add
            x[row,e,11]=remove
    return Query(pq,tuple(atoms),entities,
                 torch.tensor([t for t,_ in pairs],dtype=torch.long),
                 torch.tensor([i for _,i in pairs],dtype=torch.long),
                 torch.from_numpy(x),torch.from_numpy(present),len(effect_templates))


@torch.no_grad()
def predict(model, world, action, *, confidence=.5):
    model.eval()
    q=build_query(world,action)
    device=next(model.parameters()).device
    scores=model(q,device=device).softmax(-1).cpu()  # [P,E,3]
    # Collate repeated candidate/target pairs: each predicted edit is attached
    # to the factual address considered, NOT grounded from an effect template.
    best=torch.zeros((len(q.atoms),2),dtype=torch.float32)
    for row,atom_idx in enumerate(q.atom_indices.tolist()):
        best[atom_idx]=torch.maximum(best[atom_idx],scores[row,:,1:].max(dim=0).values)
    facts=set(world.facts)
    edits=[]
    for idx,atom in enumerate(q.atoms):
        strength,choice=best[idx].max(dim=0)
        op=int(choice.item())+1
        if float(strength) < confidence:
            continue
        if op==1 and atom not in facts:
            facts.add(atom); edits.append(('add',atom))
        elif op==2 and atom in facts:
            facts.remove(atom); edits.append(('remove',atom))
    return world.with_facts(facts),{'edits':tuple(edits),'atoms_examined':len(q.atoms),
                    'pair_count':len(q.atom_indices)}


@torch.no_grad()
def rollout(model,world,actions):
    sequence=[]
    for a in actions:
        world,_=predict(model,world,a)
        sequence.append(world)
    return sequence
