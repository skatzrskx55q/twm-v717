"""v5.6 acceptance: learned collisions + independent two-variable grounding."""
from dataclasses import replace
import inspect
from pathlib import Path
import pytest
import torch
from twm.schema import Atom, Action, World
from twm_v55.holdout import novel_effect_world
from twm_v54.teacher import reference_next
from twm_v56.model import FinalFactModel
from twm_v56.inference import predict,rollout
from twm_v56.scenarios import collision_world
from twm_v56.pair_scenarios import (key_door_world,relational_effect_world,
                                   mixed_eight_step_story)
from twm_v56.pair_world import PairRule
from twm_v56.pair_inference import build_pair_query,predict_pair,mixed_rollout
from twm_v56.pair_teacher import reference_next_pair
from twm_v56.pair_eval import changed_law_pair,reversed_conditions_world
import twm_v56.inference as runtime
import twm_v56.pair_inference as pair_runtime
import twm_v56.model as learned

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module',params=(60,61,62))
def model(request):
    torch.set_num_threads(1)
    m=FinalFactModel()
    ckpt=torch.load(ROOT/f'checkpoints/v56_seed{request.param}.pt',weights_only=True,
                    map_location='cpu')
    m.load_state_dict(ckpt['state_dict'])
    return m.eval()


def test_inference_is_neural_not_teacher():
    for obj in (runtime,pair_runtime,learned):
        source=inspect.getsource(obj)
        assert 'from twm_v54.teacher' not in source
        assert 'from .pair_teacher' not in source
        assert 'reference_next(' not in source
        assert 'reference_next_pair(' not in source
        assert 'reference_selected(' not in source
        assert 'instantiate(' not in source
    assert issubclass(FinalFactModel,torch.nn.Module)

@pytest.mark.parametrize('seed',(31_000_016,31_000_095))
def test_historical_collisions_resolved(model,seed):
    w,a=novel_effect_world(seed,kind='samepred')
    got,_=predict(model,w,a)
    assert got.facts==reference_next(w,a).facts

@pytest.mark.parametrize('seed',range(10))
def test_new_conflicts_and_noops(model,seed):
    w,a=collision_world(60_000_000+seed)
    got,_=predict(model,w,a)
    assert got.facts==reference_next(w,a).facts

@pytest.mark.parametrize('family',('pair','swapped','quad','alias'))
@pytest.mark.parametrize('seed',range(5))
def test_two_independent_entities_in_effects(model,family,seed):
    w,a=relational_effect_world(81_000_000+seed,family=family)
    gold=reference_next_pair(w,a)
    pred,_=predict_pair(model,w,a)
    assert pred.facts==gold.facts

@pytest.mark.parametrize('seed',range(5))
def test_two_variable_semantics_new_conditions(model,seed):
    w,a=reversed_conditions_world(82_000_000+seed)
    got,_=predict_pair(model,w,a)
    assert got.facts==reference_next_pair(w,a).facts

@pytest.mark.parametrize('seed',range(8))
def test_counterfactual_effect_addressee(model,seed):
    (w,a),(v,b)=changed_law_pair(83_000_000+seed)
    assert w.facts==v.facts and a==b
    g1=reference_next_pair(w,a)
    g2=reference_next_pair(v,b)
    p1,_=predict_pair(model,w,a)
    p2,_=predict_pair(model,v,b)
    assert p1.facts==g1.facts and p2.facts==g2.facts


def test_pair_uses_both_free_variables(model):
    w,a=key_door_world(83_500_000)
    q=build_pair_query(w,a)
    assert len(q.pointer.entities)==len(w.entities)**2
    assert len(a.args)==1
    assert len(q.target_indices)>len(w.entities)
    assert len(q.atoms)>0
    p,_=predict_pair(model,w,a)
    assert p.facts==reference_next_pair(w,a).facts


def test_autonomous_mixed_eight_step(model):
    w,acts=mixed_eight_step_story()
    predicted=mixed_rollout(model,w,acts)
    for a,g in zip(acts,predicted):
        w=reference_next_pair(w,a) if isinstance(w.rules[a.name],PairRule) else reference_next(w,a)
        assert g.facts==w.facts


def test_pair_renaming_equivariance(model):
    w,a=relational_effect_world(85_000_001,family='swapped')
    pred,_=predict_pair(model,w,a)
    mapping={x:'z'+str(i).zfill(4) for i,x in enumerate(reversed(sorted(w.entities)))}
    renamed=World({mapping[k]:v for k,v in w.entities.items()},
        frozenset(Atom(f.pred,tuple(mapping[z] for z in f.args)) for f in w.facts),w.rules)
    anew=Action(a.name,tuple(mapping[z] for z in a.args))
    other,_=predict_pair(model,renamed,anew)
    assert other.facts==frozenset(Atom(f.pred,tuple(mapping[z] for z in f.args))
                                    for f in pred.facts)


def test_pair_capacity_guard(model):
    w,a=key_door_world(86_000_001)
    with pytest.raises(ValueError,match='capacity'):
        build_pair_query(w,a,max_entities=2)
    with pytest.raises(ValueError,match='capacity'):
        build_pair_query(w,a,max_pairs=2)
    with pytest.raises(ValueError,match='capacity'):
        build_pair_query(w,a,max_atoms=2)


def test_validator_rejects_undeclared_variable():
    w,a=key_door_world(87_000_001)
    rule=w.rules[a.name]
    bad=replace(rule,additions=(Atom('wrong',('undeclared',)),))
    other=World(w.entities,w.facts,{a.name:bad})
    with pytest.raises(ValueError,match='Undeclared'):
        build_pair_query(other,a)


def test_autonomous_24_step_cyclic(model):
    from twm_v56.pair_scenarios import cyclic_story
    w,acts=cyclic_story(cycles=8)
    pred=mixed_rollout(model,w,acts)
    changes=0
    for act,p in zip(acts,pred):
        nxt=reference_next_pair(w,act) if isinstance(w.rules[act.name],PairRule) else reference_next(w,act)
        changes+=nxt.facts!=w.facts
        assert p.facts==nxt.facts
        w=nxt
    assert len(acts)==24 and changes>=15


@pytest.mark.parametrize('seed',range(5))
def test_scaling_to_eleven_entities(model,seed):
    w,a=key_door_world(88_000_000+seed,keys=5,doors=5)
    assert len(w.entities)==11
    pred,_=predict_pair(model,w,a)
    assert pred.facts==reference_next_pair(w,a).facts
