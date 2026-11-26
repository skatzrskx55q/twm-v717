"""TRANSPARENT EVALUATION-ONLY symbolic alternative with NEURAL validity.

Unlike v2.4's oracle-gated comparator, this never uses task.valid, task.truth,
Task.alignment or causal source labels. Its hard-coded graph-path enumeration is
exactly the semantic infrastructure TWM's manifest does NOT allow as the final
neural world model. It exists only as a competitive, clearly marked baseline.
"""
from collections import defaultdict
from twm.schema import Atom
from twm_v23.model import changes
import torch


def adjacency(world):
    output=defaultdict(list)
    for atom in world.facts:
        for i,u in enumerate(atom.args):
            for j,v in enumerate(atom.args):
                if i!=j:
                    output[u].append(((atom.pred,len(atom.args),i,j),v))
    return output


@torch.no_grad()
def symbolically_transfer_with_neural_legality(demo,target,action,neural_model,
                                               max_depth=10,max_states=100000):
    """Returns world and diagnostic dict; no private Task/simulator inputs."""
    neural_model.eval()
    # Same learned validity as the neural predictor; no ground-truth validity.
    valid_probability=float(neural_model(demo,target,action)['validity'].sigmoid())
    if valid_probability<.5:
        return target.copy(),{'status':'invalid_action','probability':valid_probability,
                              'abstained_edits':0}
    direct=dict(zip(demo.action.args,action.args))
    src_edges=adjacency(demo.before);dst_edges=adjacency(target)
    def destination(src):
        if src in direct:return direct[src],False
        # Enumerate simple SOURCE paths from action anchors to edited node.
        # Apply each path's full edge-signature sequence to the TARGET graph.
        # Multiple independently observed paths give CONSTRAINT INTERSECTION:
        # an extra marker link can disambiguate an otherwise identical twin.
        paths=[]
        frontier=[(anchor,(anchor,),()) for anchor in direct]
        visited_states=0
        for _ in range(max_depth):
            next_frontier=[]
            for u,seen,codes in frontier:
                for sig,w in src_edges[u]:
                    if w in seen:continue
                    route=codes+(sig,)
                    if w==src:paths.append((seen[0],route))
                    else:next_frontier.append((w,seen+(w,),route))
                    visited_states+=1
                    if visited_states>max_states:return None,True
            frontier=next_frontier
            if not frontier:break
        if not paths:return None,True
        candidate_sets=[]
        for anchor,route in paths:
            possible={direct[anchor]}
            for sig in route:
                possible={node2 for node in possible for esig,node2 in dst_edges[node]
                          if esig==sig}
                if not possible:break
            if possible:candidate_sets.append(possible)
        if not candidate_sets:return None,True
        possible=set.intersection(*candidate_sets)
        if len(possible)==1:return next(iter(possible)),False
        return None,True
    updated=set(target.facts);abstained=0;applied=0
    for a,sign in changes(demo):
        converted=[];ambiguous=False
        for arg in a.args:
            target_obj,missing=destination(arg)
            if missing:ambiguous=True;break
            converted.append(target_obj)
        if ambiguous:
            abstained+=1;continue
        atom=Atom(a.pred,tuple(converted))
        if sign==1:updated.add(atom)
        else:updated.discard(atom)
        applied+=1
    return target.with_facts(updated),{
        'status':'partial_ambiguous' if abstained else 'complete',
        'probability':valid_probability,'abstained_edits':abstained,
        'applied_edits':applied}
