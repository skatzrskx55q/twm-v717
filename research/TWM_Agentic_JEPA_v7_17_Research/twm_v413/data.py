"""Evaluation/training ONLY: synthetic hidden laws. Never imported by inference."""
from dataclasses import replace
import random
from twm.schema import Atom
from twm_v410.data import make_task
from twm_v410.model import CONTEXTS,relation_endpoints
from .model import LAWS

LAW_TRUTHS={law.truth for law in LAWS}

def make_program_task(rng,relations=3,arity=2,kind='structured',restrict_source_holdout=True):
    """Use same unbiased graph scaffold as v4.10; replace only hidden causal laws.

    For 'novel', target's effect relation follows a stable unknown 8-bit law,
    not any law in the restricted grammar.  The hidden final context may also
    differ in an unidentifiable way; no method is promised perfect detection.
    """
    base=make_task(rng,relations=relations,arity=arity,category='matched')
    src_names=tuple(sorted(base.hidden_source_profiles))
    target_to_source={t:next(s for s in src_names if base.hidden_source_profiles[s]==table)
                      for t,table in base.hidden_target_profiles.items()}
    eligible=[law for law in LAWS if 2<=sum(law.truth)<=6]
    if kind=='xor3':
        main=next(law for law in eligible if law.name=='xor(c0,c1,c2)')
        remaining=[x for x in eligible if x.truth!=main.truth]
        selected=[main,*rng.sample(remaining,relations-1)]
    else:selected=rng.sample(eligible,relations)
    src_laws={s:law.truth for s,law in zip(src_names,selected)}
    tgt_laws={t:src_laws[s] for t,s in target_to_source.items()}
    source_main=src_names[0]
    mapped=next(t for t,s in target_to_source.items() if s==source_main)
    if kind in ('novel','two_novel'):
        choices=[tuple(rng.randrange(2) for _ in range(8)) for _ in range(1800)]
        choices=[c for c in choices if c not in LAW_TRUTHS and
                 2<=sum(c)<=6 and sum(a!=b for a,b in zip(c,src_laws[source_main]))>=2]
        if not choices:raise RuntimeError('could not synthesize open-world law')
        tgt_laws[mapped]=rng.choice(choices)
        true_target_main=None
        if kind=='two_novel':
            others=[t for t in tgt_laws if t!=mapped]
            if not others:raise ValueError('two_novel requires >=2 relations')
            tgt_laws[others[0]]=rng.choice([c for c in choices if c!=tgt_laws[mapped]])
    else:true_target_main=mapped
    active=[c for i,c in enumerate(CONTEXTS) if src_laws[source_main][i]]
    heldout=rng.choice(active)
    if kind=='hidden_counterexample':
        arr=list(tgt_laws[mapped]);arr[CONTEXTS.index(heldout)]=0
        tgt_laws[mapped]=tuple(arr)
        true_target_main=None
    root=base.action.args[0]
    tgt_static={a for a in base.target.facts if not a.pred.startswith('ctx_')}
    target=base.target.with_facts(tgt_static|{Atom(f'ctx_{i}',(root,)) for i,b in enumerate(heldout) if b})
    endpoints=relation_endpoints(target,root)
    expected=target if true_target_main is None else target.with_facts(set(target.facts)|{Atom('lit',(endpoints[mapped],))})
    return replace(base,source_observations=(),target=target,expected=expected,
                   hidden_source_profiles=src_laws,hidden_target_profiles=tgt_laws,
                   hidden_target_for_main=true_target_main,heldout_context=heldout,
                   category=kind)
