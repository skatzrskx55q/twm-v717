"""v3.1 integration and strict epistemic/causal boundary tests."""
import ast,inspect,random
import pytest
import torch
from twm.schema import World,Rule,Atom,Action
from twm_v27.model import Observation
from twm_v28.model import load as load_v28
from twm_v31.data import make_mixed_trial
from twm_v31.hybrid import load,HybridTransition,StepRequest,rollout

@pytest.fixture(scope='module')
def engine():
    torch.set_num_threads(1)
    return load()

@pytest.mark.parametrize('depth',[2,4,7,9])
def test_mixed_sources_full_state(engine,depth):
    rng=random.Random(31500+depth)
    for _ in range(4):
        t=make_mixed_trial(rng,depth)
        o=engine.predict(t.world,t.action,t.observations,'partial')
        assert o.status=='complete' and o.valid is True
        assert o.state.facts==t.truth.facts
        assert o.audit['extra_additions']>=1
        assert o.audit['rule_validity_probability']>.5


def test_declared_only_skips_observed_extra_changes(engine):
    t=make_mixed_trial(random.Random(3116),depth=4)
    x=engine.predict(t.world,t.action,t.observations,'complete')
    assert x.state.facts==t.rule_only_truth.facts
    assert x.audit['observations_ignored_as_rule_is_complete']==len(t.observations)


def test_partial_needs_controls(engine):
    t=make_mixed_trial(random.Random(3168),depth=3)
    performed=tuple(o for o in t.observations if o.performed)
    x=engine.predict(t.world,t.action,performed,'partial')
    assert x.state.facts==t.world.facts and x.valid is None
    assert x.status=='empirical_insufficient_controls'


def test_partial_needs_observations(engine):
    t=make_mixed_trial(random.Random(3169),depth=3)
    x=engine.predict(t.world,t.action,(),'partial')
    assert x.status=='insufficient_observations' and x.state.facts==t.world.facts


def test_invalid_rule_blocks_any_demonstrated_effect(engine):
    t=make_mixed_trial(random.Random(3170),depth=3,invalid=True)
    x=engine.predict(t.world,t.action,t.observations,'partial')
    assert x.status=='invalid_action' and x.valid is False
    assert x.state.facts==t.world.facts==t.truth.facts


def test_absent_rule_with_complete_book_forbidden(engine):
    t=make_mixed_trial(random.Random(3171),depth=3)
    w=World(t.world.entities,t.world.facts,{})
    x=engine.predict(w,t.action,t.observations,'complete')
    assert x.status=='invalid_action' and x.state.facts==w.facts


def test_absent_rule_with_incomplete_book_yields_conditional(engine):
    t=make_mixed_trial(random.Random(3172),depth=3)
    w=World(t.world.entities,t.world.facts,{})
    x=engine.predict(w,t.action,t.observations,'partial')
    assert x.valid is None and x.status=='conditional_on_success'
    assert x.state.facts==w.facts
    assert x.conditional_state is not None
    assert x.conditional_state.facts!=w.facts


def test_observed_only_does_not_commmit_without_legality(engine):
    t=make_mixed_trial(random.Random(3173),depth=3)
    x=engine.predict(t.world,t.action,t.observations,'observed')
    assert x.status=='conditional_on_success' and x.valid is None
    assert x.state.facts==t.world.facts
    assert x.conditional_state is not None
    assert x.conditional_state.facts!=x.state.facts


def test_ambiguous_graph_fail_closed(engine):
    # Missing controls triggers abstention even if explicit rule component
    # would otherwise have decided the declared effects correctly.
    t=make_mixed_trial(random.Random(3174),depth=3)
    x=engine.predict(t.world,t.action,tuple(o for o in t.observations if o.performed),'partial')
    assert x.valid is None and x.state.facts==t.world.facts


def test_rule_renaming_changes_rule_side_only(engine):
    t=make_mixed_trial(random.Random(3175),depth=4)
    old=t.world.rules[t.action.name]
    bad=Rule(old.action,old.params,(Atom('absent_counterfactual',(old.params[0],)),),
             old.additions,old.removals)
    changed=World(t.world.entities,t.world.facts,{t.action.name:bad})
    x=engine.predict(changed,t.action,t.observations,'partial')
    assert x.valid is False and x.state.facts==changed.facts


def test_rollout_uses_previous_predicted_state(engine):
    t=make_mixed_trial(random.Random(3176),depth=3)
    # Second run changes only new explicit rule's precondition to a fact
    # created by FIRST model prediction; it must not peek at oracle states.
    first=engine.predict(t.world,t.action,t.observations,'partial')
    assert first.status=='complete'
    made=next(iter(first.added))
    new_action=Action('followup',(t.action.args[0],))
    rule=Rule('followup',('actor',),(Atom(made.pred,('actor',)),) if made.args==(t.action.args[0],) else
              (Atom('satisfied_after_first',('actor',)),),
              (Atom('finished',('actor',)),),tuple())
    # Use an unambiguous explicitly created fact as dependency.
    initial_rule=t.world.rules[t.action.name]
    produced=Atom(initial_rule.additions[0].pred,(t.action.args[0],))
    rule=Rule('followup',('actor',),(Atom(produced.pred,('actor',)),),
              (Atom('finished',('actor',)),),tuple())
    w=t.world.copy();w.rules['followup']=rule
    seq=(StepRequest(t.action,t.observations,'partial'),
         StepRequest(new_action,(),'complete'))
    got=rollout(engine,w,seq)
    assert got.status=='complete' and len(got.steps)==2
    assert Atom('finished',(t.action.args[0],)) in got.final.facts
    assert produced not in w.facts and produced in got.steps[0].state.facts


def test_rollout_abstains_and_does_not_advance(engine):
    t=make_mixed_trial(random.Random(3177),depth=3)
    bad=tuple(o for o in t.observations if o.performed)
    got=rollout(engine,t.world,[StepRequest(t.action,bad,'partial'),
                               StepRequest(t.action,t.observations,'partial')])
    assert got.status=='empirical_insufficient_controls'
    assert len(got.steps)==1 and got.final.facts==t.world.facts


def test_inference_no_teacher_or_generation_imports():
    import twm_v31.hybrid as mod
    code=inspect.getsource(mod)
    mods=[n.module for n in ast.walk(ast.parse(code)) if isinstance(n,ast.ImportFrom)]
    for module in ('twm.oracle','twm_v31.data','twm_v28.data','twm_v30.data'):
        assert module not in mods


def test_load_rejects_contradictory_validity_engines():
    # Existing learned legality checks have incompatible assumptions;
    # silently switching between them would invalidate the contract.
    from twm_v30.model import load as load_rules
    with pytest.raises(ValueError):
        HybridTransition(load_rules(),load_v28(validity=True))


def test_mode_validation(engine):
    t=make_mixed_trial(random.Random(3199),depth=3)
    with pytest.raises(ValueError):engine.predict(t.world,t.action,t.observations,'guess')


def test_incompatible_observations_abstain(engine):
    t=make_mixed_trial(random.Random(3128),depth=3)
    renamed=tuple(Observation(o.before,o.after,Action('different_action',o.action.args),
                              o.performed,o.group_id) for o in t.observations)
    x=engine.predict(t.world,t.action,renamed,'partial')
    assert x.status=='incompatible_observations' and x.state.facts==t.world.facts


def test_counterfactual_rule_effect_different_but_same_observations(engine):
    t=make_mixed_trial(random.Random(3129),depth=4)
    old=t.world.rules[t.action.name]
    # Change declared effect but keep action, facts, remote observations fixed.
    new_pred='completely_new_declared_fact'
    variant=Rule(old.action,old.params,old.conditions,
                 (Atom(new_pred,(old.params[0],)),),old.removals)
    w2=World(t.world.entities,t.world.facts,{t.action.name:variant})
    x=engine.predict(t.world,t.action,t.observations,'partial')
    y=engine.predict(w2,t.action,t.observations,'partial')
    assert x.valid is y.valid is True
    assert x.state.facts!=y.state.facts
    assert Atom(new_pred,(t.action.args[0],)) in y.state.facts
    assert set(x.state.facts ^ y.state.facts)=={
       Atom(old.additions[0].pred,(t.action.args[0],)),
       Atom(new_pred,(t.action.args[0],))}


def test_partial_preserves_unrelated_background_fact(engine):
    t=make_mixed_trial(random.Random(3130),depth=4)
    unrelated=Atom('unchanged_background', (t.action.args[-1],))
    w=t.world.with_facts(t.world.facts|{unrelated})
    x=engine.predict(w,t.action,t.observations,'partial')
    assert x.status=='complete' and unrelated in x.state.facts
