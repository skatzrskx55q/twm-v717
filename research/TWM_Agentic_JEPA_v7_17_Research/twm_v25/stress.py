"""TEST-DATA ONLY: truly ambiguous and disambiguated twin destinations.

If two identical endpoints have identical public structure, which one is the
'correct' target is not identifiable; the proper response is uncertainty, not
an exact-state boast. If an extra cross-anchor link identifies one endpoint,
the experiment tests combined evidence across alternative routes.
"""
import random
from dataclasses import replace
from twm.schema import Atom
from twm_v23.types import Demonstration
from .data import multi_hop_episode,symbol


def twin_endpoint_episode(rng,split='stress',hops=5,marker=False):
    task=multi_hop_episode(rng,split=split,hops=hops,distractors=3,valid=True)
    # Training-only metadata gives the *chosen* end; the model never sees it.
    source_end=next(iter([a.args[0] for a in task.causal_source_atoms
                          if a.pred.find('remote_effect')>=0]))
    chosen=task.alignment[source_end]
    original=next(f for f in task.target.facts if chosen in f.args
            and 'edge_' in f.pred)
    twin=symbol(rng,'indistinguishable_twin',split)
    target=task.target.copy();truth=task.truth.copy()
    target.entities[twin]=target.entities[chosen]
    truth.entities[twin]=target.entities[chosen]
    clone=Atom(original.pred,tuple(twin if x==chosen else x for x in original.args))
    target=target.with_facts(target.facts|{clone})
    truth=truth.with_facts(truth.facts|{clone})
    demo=task.demonstration
    if marker:
        # A second edge from the endpoint to a DIFFERENT, already anchored
        # action role is a genuine second constraint, not a name hint.
        pred=symbol(rng,'disambiguation_link',split)
        source_marker=Atom(pred,(source_end,demo.action.args[1]))
        target_marker=Atom(pred,(chosen,task.action.args[1]))
        demo=Demonstration(demo.before.with_facts(demo.before.facts|{source_marker}),
                          demo.action,
                          demo.after.with_facts(demo.after.facts|{source_marker}))
        target=target.with_facts(target.facts|{target_marker})
        truth=truth.with_facts(truth.facts|{target_marker})
    return replace(task,demonstration=demo,target=target,truth=truth),chosen,twin


def pointer_tie(model,task,atol=1e-5):
    import torch
    model.eval()
    with torch.no_grad():out=model(task.demonstration,task.target,task.action)
    source_end=next(a.args[0] for a in task.causal_source_atoms if 'remote_effect' in a.pred)
    i=next(k for k,(a,_) in enumerate(out['observed']) if source_end in a.args and 'remote_effect' in a.pred)
    j=out['observed'][i][0].args.index(source_end)
    values=out['ptr'][i][j]
    top2=torch.topk(values,k=2).values
    return float(top2[0]-top2[1]),out['entities'][int(values.argmax())],float(out['gate'][i].sigmoid())
