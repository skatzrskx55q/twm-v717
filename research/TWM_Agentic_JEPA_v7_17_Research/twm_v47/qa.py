"""Strict invariance evaluation (does not import the synthetic generator in inference)."""
from dataclasses import dataclass
import random
from twm.schema import Action,Atom,World
from twm_v23.types import Demonstration
from .model import transition_predict


def rename_task(task, seed, rename_entities=True, rename_predicates=True, scramble_order=True):
    """Return permuted support & target inputs and mapping to expected output.

    Action roles are preserved: source action maps source IDs, target action
    maps target IDs. This was violated by the historical v4.6 test fixture.
    """
    rng=random.Random(seed)
    original_ids=set(task.demo.before.entities)|set(task.target.entities)
    ids=list(sorted(original_ids)); rng.shuffle(ids)
    ent={x:f'opaque_e_{i:04d}_{seed}' for i,x in enumerate(ids)} if rename_entities else {x:x for x in ids}
    preds=set(a.pred for w in (task.demo.before,task.demo.after,task.target) for a in w.facts)
    pp=list(sorted(preds));rng.shuffle(pp)
    pred={x:f'opaque_pred_{i:04d}_{seed}' for i,x in enumerate(pp)} if rename_predicates else {x:x for x in pp}
    def ww(world):
        e=list(world.entities.items()); a=list(world.facts)
        if scramble_order:rng.shuffle(e);rng.shuffle(a)
        return World({ent[k]:v for k,v in e},frozenset(Atom(pred[f.pred],tuple(ent[x] for x in f.args)) for f in a),dict(world.rules))
    before=ww(task.demo.before);after=ww(task.demo.after);target=ww(task.target)
    demo=Demonstration(before,Action(task.demo.action.name,tuple(ent[x] for x in task.demo.action.args)),after)
    action=Action(task.action.name,tuple(ent[x] for x in task.action.args))
    return demo,target,action,ent,pred


def matching_prediction(first, second, ent, pred):
    # Exact equivariance of state, changes and decision; not a numerical
    # distance between latent representations.
    renamed=frozenset(Atom(pred[a.pred],tuple(ent[x] for x in a.args)) for a in first.world.facts)
    ren_changes=tuple((Atom(pred[a.pred],tuple(ent[x] for x in a.args)),sign) for a,sign in first.changes)
    return (first.status==second.status and renamed==second.world.facts
            and set(ren_changes)==set(second.changes))


def run_suite(model, tasks, variants=6, seed=47001):
    rng=random.Random(seed);results=[]
    for i,t in enumerate(tasks):
        first=transition_predict(model,t.demo,t.target,t.action)
        for variant in range(variants):
            ren_seed=rng.randrange(1,2**31)
            demo,target,action,ent,pred=rename_task(t,ren_seed)
            second=transition_predict(model,demo,target,action)
            results.append({'case':i,'variant':variant,'same':matching_prediction(first,second,ent,pred),
                            'base_status':first.status,'renamed_status':second.status,
                            'base_exact':first.world.facts==t.expected.facts})
    return results
