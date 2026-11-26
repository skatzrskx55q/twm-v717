"""Transparent controls. A simple symbolic role-copy baseline is intentionally
included to prevent mistaking easy example-analogy problems for neural insight.
This module is NOT part of the TWM model or inference path.
"""
from twm.schema import Atom
from .model import changes


def noop(task):
    return task.target.copy()


def deterministic_role_copy(task):
    """Supervised benchmark control; validity label from benchmark, NOT deployable.

    Uses the task's known validity to isolate *effect-generation* capability.
    This is deliberately a generous upper-bound baseline rather than an agent.
    """
    if not task.valid: return task.target.copy()
    edits=set(task.target.facts)
    demo=task.demonstration
    for src,sign in changes(demo):
        if any(a not in demo.action.args for a in src.args):continue
        atom=Atom(src.pred,tuple(task.action.args[demo.action.args.index(v)] for v in src.args))
        if sign==1: edits.add(atom)
        else: edits.discard(atom)
    return task.target.with_facts(edits)


def deterministic_one_hop_copy(task):
    """Generous upper bound: role-copy and matching single-hop relation joins.

    Uses the evaluator's validity label; not a deployable world model. Deliberate
    transparent baseline for distinguishing a neural pointer from simple joins.
    """
    if not task.valid: return task.target.copy()
    demo=task.demonstration
    result=set(task.target.facts)
    direct=dict(zip(demo.action.args,task.action.args))
    def resolve(source_obj):
        if source_obj in direct:return direct[source_obj]
        for f in demo.before.facts:
            for i,a in enumerate(f.args):
                if a!=source_obj:continue
                for j,anchor in enumerate(f.args):
                    if i==j or anchor not in direct:continue
                    candidates=[]
                    for tf in task.target.facts:
                        if tf.pred==f.pred and len(tf.args)==len(f.args) and tf.args[j]==direct[anchor]:
                            candidates.append(tf.args[i])
                    if len(set(candidates))==1:return candidates[0]
        return None
    for src,sign in changes(demo):
        mapped=tuple(resolve(a) for a in src.args)
        if any(x is None for x in mapped):continue
        atom=Atom(src.pred,mapped)
        if sign==1:result.add(atom)
        else:result.discard(atom)
    return task.target.with_facts(result)
