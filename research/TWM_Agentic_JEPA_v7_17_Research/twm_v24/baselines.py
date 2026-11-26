"""Strong, transparent *symbolic* reference. NOT used by neural inference."""
from collections import defaultdict
from twm.schema import Atom
from twm_v23.model import changes


def oracle_gated_symbolic_join(task,max_depth=6):
    """Exact bounded path matching with ground-truth validity (upper bound).

    Finds source-node paths from action anchors and replays the signatures in
    the target graph. This is deliberately stronger than the learned pointer
    and explicitly NOT a TWM inference component.
    """
    if not task.valid:return task.target.copy()
    sb=task.demonstration.before;target=task.target
    direct=dict(zip(task.demonstration.action.args,task.action.args))
    def make_edges(w):
        out=defaultdict(list)
        for f in w.facts:
            for i,u in enumerate(f.args):
                for j,v in enumerate(f.args):
                    if i!=j:out[u].append(((f.pred,len(f.args),i,j),v))
        return out
    source_edges=make_edges(sb);target_edges=make_edges(target)
    def resolve(u):
        if u in direct:return direct[u]
        # Check every path of a given depth, restricting graph walks to simple
        # paths to prevent artificially inflated loops.
        frontier=[(anchor,(),(anchor,)) for anchor in direct]
        for _ in range(max_depth):
            next_frontier=[];options=[]
            for current,path,seen in frontier:
                for signature,v in source_edges[current]:
                    if v in seen:continue
                    newpath=path+(signature,)
                    if v==u:
                        anchor=seen[0];current_nodes={direct[anchor]}
                        for code in newpath:
                            current_nodes={n2 for n in current_nodes
                                for sig2,n2 in target_edges[n] if sig2==code}
                        options.extend(current_nodes)
                    else:next_frontier.append((v,newpath,seen+(v,)))
            if options:
                candidates=set(options)
                return next(iter(candidates)) if len(candidates)==1 else None
            frontier=next_frontier
        return None
    facts=set(target.facts)
    for atom,sign in changes(task.demonstration):
        aligned=tuple(resolve(x) for x in atom.args)
        if any(x is None for x in aligned):continue
        converted=Atom(atom.pred,aligned)
        if sign==1:facts.add(converted)
        else:facts.discard(converted)
    return target.with_facts(facts)
