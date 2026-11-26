import inspect, random
import torch
from twm.schema import Atom,Action,World,candidate_atoms
from twm.oracle import step as oracle_step
from twm_v22.model import CalibratedMatcher,restore_v2
from twm_v22.heldout import multi_effect_world
from twm_v22.benchmark import EVAL_SEED


def test_v22_monotone_per_argument_identity():
    match=CalibratedMatcher(16)
    ent={'a':'node','b':'node','c':'node'}
    q=Atom('p',('a','b'))
    facts=[Atom('p',('a','b')),Atom('p',('a','c'))]
    with torch.no_grad():
        res=match([q],facts,ent)
    assert res.pair_logits[0] > res.pair_logits[1]  # learned penalty strictly positive


def test_v22_relabeling_without_leaking_ids():
    match=CalibratedMatcher(16)
    e={'a':'node','b':'node','c':'node'}
    n={'a':'X-12','b':'Y-97','c':'Z-1'}
    with torch.no_grad():
        a=match([Atom('p',('a','b'))], [Atom('p',('a','c'))], e).evidence
        b=match([Atom('p',(n['a'],n['b']))], [Atom('p',(n['a'],n['c']))],
                {n[k]:v for k,v in e.items()}).evidence
    assert torch.allclose(a,b,atol=1e-6)


def test_v22_inference_does_not_import_oracle():
    import twm_v22.model as model
    source=inspect.getsource(model)
    assert 'from twm.oracle' not in source
    assert 'import twm.oracle' not in source


def test_v22_warmstart_checkpoint_smoke():
    m=restore_v2('checkpoints/twm_v2.pt')
    r=random.Random(33)
    w,a=multi_effect_world(r,3,4,4,20)
    pred,valid,p=m.predict(w,a)
    assert len(m.transition.matcher.net)>0
    assert pred.entities==w.entities and pred.rules==w.rules
    assert 0.<=p<=1.


def test_novel_multi_effect_cases_have_independent_oracle_labels():
    r=random.Random(41)
    for valid in [True,False]:
        w,a=multi_effect_world(r,k=3,n_add=4,n_remove=4,valid=valid)
        nxt,ok=oracle_step(w,a)
        assert ok == valid
        assert len(w.rules[a.name].additions)==4
        assert len(w.rules[a.name].removals)==4
        if valid:
            assert len(w.facts.symmetric_difference(nxt.facts))==8
        else:
            assert w.facts==nxt.facts


def test_known_candidate_enumeration_limit_recorded():
    """Regression guard: new predicates absent from facts/rules are not generable."""
    r=random.Random(5)
    w,a=multi_effect_world(r,k=2,n_add=2,n_remove=2)
    unseen=Atom('genuinely_unseen_effect',(a.args[0],))
    assert unseen not in candidate_atoms(w,a)
    # This is a disclosed limitation, not a success against the full manifesto.
