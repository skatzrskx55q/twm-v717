"""Neural predictions only; teacher and symbolic effect instantiation are absent.

The v5.5 candidate enumerator is retained for single-free-variable rules.
For two free variables a separate bounded candidate encoder is provided.
The neural arbitrator decides FINAL add, remove or preserve for each atom.
"""
import torch
from twm_v55.inference import build_query


@torch.no_grad()
def predict(model,world,action,*,confidence=.5):
    model.eval()
    q=build_query(world,action)
    return predict_query(model,world,q,confidence=confidence)


@torch.no_grad()
def predict_query(model,world,q,*,confidence=.5):
    model.eval()
    device=next(model.parameters()).device
    prob=model(q,device=device).softmax(-1).cpu()
    facts=set(world.facts)
    edits=[]
    for i,atom in enumerate(q.atoms):
        op=int(prob[i].argmax().item())
        # Require neural edit-confidence in addition to argmax to avoid spurious
        # perturbations; confidence is common to both operations.
        if op==0 or float(prob[i,op]) < confidence:
            continue
        if op==1 and atom not in facts:
            facts.add(atom);edits.append(('add',atom))
        elif op==2 and atom in facts:
            facts.remove(atom);edits.append(('remove',atom))
    return world.with_facts(facts), {'edits':tuple(edits),'atoms_examined':len(q.atoms),
                                  'pair_count':len(q.atom_indices)}


@torch.no_grad()
def rollout(model,world,actions):
    result=[]
    for action in actions:
        world,_=predict(model,world,action)
        result.append(world)
    return result
