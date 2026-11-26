"""v5.3 research acceptance: no hard-coded full effect pointers; held-out checks."""
from dataclasses import replace
import inspect
from pathlib import Path
import torch
import pytest

from twm.schema import World, Rule, Action, Atom
from twm_v52.training_data import key_door_case, external_next
from twm_v53.model import AddressSelector
from twm_v53.inference import structural_universe, encode_query, collate, predict, rollout
from twm_v53.train import evaluate, law_counterfactuals
from twm_v53.stress import unseen_grammar, assess
from twm_v53.validation import address_counterfactuals

ROOT = Path(__file__).resolve().parents[1]


def trained():
    ckpt = torch.load(ROOT/'checkpoints/v53_address_selector.pt', map_location='cpu', weights_only=True)
    model = AddressSelector(**ckpt['config'])
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model


def test_full_action_local_universe_contains_false_addresses():
    world, action = key_door_case()
    universe = structural_universe(world, action)
    rule = world.rules[action.name]
    assert len(universe) > 10 * len(rule.removals)
    assert Atom('locked', ('red_key',)) in universe
    assert Atom('locked', ('north_door',)) in universe
    assert Atom('locked', ('west_door',)) in universe  # preexisting, must be preserved
    assert Atom('locked', ('red_key',)) not in world.facts
    assert 'candidate_atoms(' not in inspect.getsource(__import__('twm_v53.inference', fromlist=['*']))


def test_effect_features_are_elementary_comparisons_not_complete_pointer_labels():
    world, action = key_door_case()
    q = encode_query(world, action)
    assert q.effects.shape[-1] == 12
    assert q.candidates.shape[-1] == 2  # presence + arity; NO declared-add/remove bits
    assert q.effects.shape[0] == len(q.atoms)
    assert q.effects.shape[1] == 1  # one effect template
    true_idx = q.atoms.index(Atom('locked', ('north_door',)))
    decoy_idx = q.atoms.index(Atom('locked', ('red_key',)))
    # Predicate and arity coincide; neural model must resolve argument position.
    assert q.effects[true_idx,0,0] == q.effects[decoy_idx,0,0] == 1.
    assert q.effects[true_idx,0,1] == q.effects[decoy_idx,0,1] == 1.
    assert q.effects[true_idx,0,2] == 1.
    assert q.effects[decoy_idx,0,2] == 0.


def test_inference_is_not_using_reference_transition(monkeypatch):
    import twm_v52.training_data as teacher
    def unavailable(*_args, **_kwargs):
        raise RuntimeError('reference transition must not be called')
    monkeypatch.setattr(teacher, 'external_next', unavailable)
    for module in ('twm_v53.inference','twm_v53.model'):
        code = inspect.getsource(__import__(module, fromlist=['*']))
        assert 'from .train' not in code
        assert 'from twm_v52.training_data' not in code
        assert 'external_next(' not in code
    w,a=key_door_case()
    pred, trace = predict(trained(),w,a)
    assert isinstance(pred,World) and trace['candidates_examined'] > 10


def test_new_data_and_new_relationships_are_not_noop_trick():
    model=trained()
    result=evaluate(model,start_seed=10_000_000,count=50)
    n_changes, possible=map(int,result['changes_exact'].split('/'))
    assert n_changes == possible and possible > 5
    keys=evaluate(model,start_seed=11_000_000,count=50,domain='keys')
    assert keys['exact'] >= 48


def test_unseen_four_argument_relations_with_distractors():
    r=assess(trained(),count=30,seed=9_000_000,max_arity=4,variable_count=4)
    assert r['exact'] >= 28
    assert r['candidates_max'] > 500
    assert r['tp'] > 0  # not a trivial copy of the initial state


def test_counterfactual_same_world_only_effect_address_changes():
    result=address_counterfactuals(trained(),count=30)
    assert result['both_exact'] >= 28
    assert result['different_predictions'] >= 28


def test_counterfactual_same_world_only_conditions_change():
    result=law_counterfactuals(trained(),count=30)
    assert result['both_exact'] >= 28
    assert result['different_predictions'] >= 28


def test_relabel_entities_preserves_prediction_equivariance():
    w,a=key_door_case()
    names={n:f'new__{(len(w.entities)-i)*59}__id' for i,n in enumerate(w.entities)}
    relabel=lambda fact:Atom(fact.pred,tuple(names[t] for t in fact.args))
    renamed=World({names[k]:v for k,v in w.entities.items()},
                  frozenset(relabel(f) for f in w.facts), w.rules)
    a2=Action(a.name,tuple(names[k] for k in a.args))
    p1,_=predict(trained(),w,a)
    p2,_=predict(trained(),renamed,a2)
    assert {relabel(f) for f in p1.facts} == p2.facts


def test_manual_autonomous_unlock_take_unlock_chain():
    m=trained()
    w=World({'Anna':'person','red_key':'key','blue_key':'key','north':'door','west':'door'},
      frozenset({Atom('near',('Anna','red_key')),Atom('near',('Anna','north')),
                 Atom('fits',('red_key','north')),Atom('locked',('north',)),
                 Atom('locked',('west',)),Atom('fits',('blue_key','west'))}),
      {'take':Rule('take',('who','what'),(Atom('near',('who','what')),),
                  (Atom('holds',('who','what')),),()),
       'unlock':Rule('unlock',('who','what','door'),
                (Atom('holds',('who','what')),Atom('fits',('what','door')),
                 Atom('near',('who','door'))),(),(Atom('locked',('door',)),))})
    actions=[Action('unlock',('Anna','red_key','north')),
             Action('take',('Anna','red_key')),
             Action('unlock',('Anna','red_key','north'))]
    states=rollout(m,w,actions)
    assert states[0].facts == w.facts
    assert Atom('holds',('Anna','red_key')) in states[1].facts
    assert Atom('locked',('north',)) not in states[2].facts
    assert Atom('locked',('west',)) in states[2].facts
    for prev,a,nxt in zip([w]+states[:-1],actions,states):
        again,_=predict(m,prev,a)
        assert again.facts == nxt.facts


def test_padding_is_not_a_new_physical_signal():
    m=trained()
    small,a=key_door_case()
    large,b=unseen_grammar(9_000_010)
    q1,q2=encode_query(small,a),encode_query(large,b)
    with torch.no_grad():
        independent=m(*collate([q1]))[0,:len(q1.atoms)]
        batched=m(*collate([q1,q2]))[0,:len(q1.atoms)]
    assert torch.allclose(independent,batched,atol=1e-5,rtol=1e-5)


def test_combinatorial_explosion_guard_explicit():
    args=tuple(f'e{i}' for i in range(10))
    w=World({n:'kind' for n in args},frozenset(),
            {'operate':Rule('operate',tuple(f'p{i}' for i in range(10)),(),
                            (Atom('hidden',('p0','p1','p2','p3')),),())})
    with pytest.raises(ValueError,match='Candidate universe exceeds'):
        structural_universe(w,Action('operate',args),max_atoms=100)


def test_untrained_network_is_not_trusted_for_accuracy():
    m=trained()
    w,a=key_door_case()
    expected=external_next(w,a)
    predicted,_=predict(m,w,a)
    assert predicted.facts == expected.facts


def test_autonomous_seven_action_transfer_then_second_door():
    from twm_v53.scenarios import seven_action_story
    world,actions=seven_action_story()
    states=rollout(trained(),world,actions)
    teacher=world
    for action,state in zip(actions,states):
        teacher=external_next(teacher,action)
        assert state.facts == teacher.facts
    last=states[-1]
    assert Atom('holds',('Ben','red')) in last.facts
    assert Atom('holds',('Anna','red')) not in last.facts
    assert Atom('holds',('Anna','blue')) in last.facts
    assert Atom('locked',('north',)) not in last.facts
    assert Atom('locked',('west',)) not in last.facts


def test_removing_effect_evidence_destroys_changed_fact_predictions():
    model=trained()
    class RemovedEffectEvidence(torch.nn.Module):
        def __init__(self,core):
            super().__init__()
            self.core=core
        def probabilities(self,c,cm,a,am,e,em):
            return self.core(c,cm,a,am,torch.zeros_like(e),em).softmax(-1)
    ablated=evaluate(RemovedEffectEvidence(model), start_seed=10_000_000, count=50)
    original=evaluate(model, start_seed=10_000_000, count=50)
    assert original['exact'] > ablated['exact']
    assert int(original['changes_exact'].split('/')[0]) > 0
    assert int(ablated['changes_exact'].split('/')[0]) == 0
