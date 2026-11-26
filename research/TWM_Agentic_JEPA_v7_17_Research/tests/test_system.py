import random
import torch
from twm.data import canonical_demo, sample_example, rules_for
from twm.schema import Atom, Action, World, candidate_atoms
from twm.oracle import step
from twm.model import TWM_JEPA, objective


def test_oracle_sparse():
    world, actions = canonical_demo()
    before = world.facts
    one, accepted = step(world, actions[0])
    assert accepted
    assert Atom('at', ('RedKey', 'Hall')) not in one.facts
    assert Atom('has', ('Anna', 'RedKey')) in one.facts
    assert (before - {Atom('at', ('RedKey', 'Hall'))}).issubset(one.facts)
    two, accepted = step(one, actions[1]); assert accepted
    assert Atom('unlocked', ('NorthDoor',)) in two.facts
    three, accepted = step(two, actions[2]); assert accepted
    assert Atom('opened', ('NorthDoor',)) in three.facts


def test_counterfactual_oracle():
    world, actions = canonical_demo()
    w, _ = step(world, actions[0])
    other = World(dict(w.entities), frozenset(w.facts), rules_for('powers'))
    _, accepted = step(w, actions[1]); assert accepted
    rejected_world, accepted = step(other, actions[1]); assert not accepted
    assert rejected_world.facts == other.facts


def test_prototype_training_and_inference():
    model = TWM_JEPA(dim=32, layers=1)
    w, a, next_world, ok = sample_example(random.Random(4))
    res = model(w, a, next_world)
    assert len(res['candidates']) == res['edits'].shape[0]
    loss, _ = objective(res, w, next_world, ok)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.transition.parameters())
    model.update_ema()
    pred, valid, prob = model.predict(w, a)
    assert isinstance(pred, World) and 0 <= prob <= 1


def test_relabel_equivariance():
    torch.manual_seed(88)
    model = TWM_JEPA(dim=32, layers=1).eval()
    w, a, _, _ = sample_example(random.Random(91))
    fresh = {name: 'remap_' + str(i) for i, name in enumerate(reversed(list(w.entities)))}
    shuffled_entities = dict(reversed([(fresh[key], value) for key, value in w.entities.items()]))
    changed = World(shuffled_entities, frozenset(
        Atom(f.pred, tuple(fresh[x] for x in f.args)) for f in w.facts), dict(w.rules))
    changed_action = Action(a.name, tuple(fresh[x] for x in a.args))
    with torch.no_grad():
        z0 = model(w, a)
        z1 = model(changed, changed_action)
    assert torch.allclose(z0['validity'], z1['validity'], atol=2e-4)
    delta0 = {fact: vec for fact, vec in zip(z0['candidates'], z0['edits'])}
    delta1 = {Atom(f.pred, tuple({v:k for k,v in fresh.items()}[x] for x in f.args)): vec
              for f, vec in zip(z1['candidates'], z1['edits'])}
    assert set(delta0) == set(delta1)
    assert all(torch.allclose(delta0[f], delta1[f], atol=2e-4) for f in delta0)


def test_model_never_imports_oracle():
    import inspect, twm.model
    src = inspect.getsource(twm.model)
    assert 'from .oracle import' not in src
    assert 'import twm.oracle' not in src
