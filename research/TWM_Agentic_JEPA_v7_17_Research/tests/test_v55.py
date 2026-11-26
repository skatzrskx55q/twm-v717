"""v5.5 integration/regression invariants. Teacher only used inside tests."""
from dataclasses import replace
from pathlib import Path
import inspect
import random
import pytest
import torch
from twm.schema import World,Atom,Action
from twm_v54.teacher import reference_next
from twm_v54.scenarios import eight_step_story
from twm_v55.scenarios import training_world
from twm_v55.holdout import novel_effect_world,law_flip_pair
from twm_v55.inference import build_query,predict,rollout
from twm_v55.model import JointTransition
import twm_v55.inference as runtime

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def model():
    torch.set_num_threads(1)
    m=JointTransition()
    ckpt=torch.load(ROOT/'checkpoints/v55_seed57_template.pt',map_location='cpu',weights_only=True)
    m.load_state_dict(ckpt['state_dict'])
    m.eval()
    return m


def test_no_teacher_in_runtime():
    source=inspect.getsource(runtime)
    assert 'from twm_v54.teacher' not in source
    assert 'reference_next(' not in source
    assert 'reference_selected(' not in source
    assert 'instantiate(' not in source
    assert 'bind_pattern(' not in source
    assert 'world.rules[action.name].additions:' not in source


def test_edits_not_syntactic_application(model):
    w,a=training_world(37,force=True)
    q=build_query(w,a)
    assert len(q.atoms)>0
    assert len(q.atom_indices)>len(q.atoms)  # many potential worlds/targets
    assert len(q.targets)>len(a.args)
    expected=reference_next(w,a)
    guess,meta=predict(model,w,a)
    assert guess.facts==expected.facts
    assert meta['pair_count']>meta['atoms_examined']

@pytest.mark.parametrize('seed',range(10))
def test_new_worlds(model,seed):
    w,a=training_world(28_000_000+seed)
    got,_=predict(model,w,a)
    assert got.facts==reference_next(w,a).facts

@pytest.mark.parametrize('kind',('reverse','fourth'))
def test_unseen_effect_positions(model,kind):
    w,a=novel_effect_world(39_000_000,kind=kind)
    got,_=predict(model,w,a)
    assert got.facts==reference_next(w,a).facts

@pytest.mark.parametrize('seed',range(10))
def test_counterfactual_op_flip(model,seed):
    (wa,a),(wb,aa)=law_flip_pair(41_000_000+seed)
    ea=reference_next(wa,a);eb=reference_next(wb,aa)
    assert wa.facts==wb.facts
    assert ea.facts!=eb.facts
    pa,_=predict(model,wa,a);pb,_=predict(model,wb,aa)
    assert pa.facts==ea.facts and pb.facts==eb.facts


def test_autonomous_eight_step(model):
    w,acts=eight_step_story()
    states=rollout(model,w,acts)
    for action,predicted in zip(acts,states):
        w=reference_next(w,action)
        assert w.facts==predicted.facts


def rename_world(world,action):
    mapping={x:f'z_{i:04d}' for i,x in enumerate(reversed(sorted(world.entities)))}
    facts={Atom(f.pred,tuple(mapping[x] for x in f.args)) for f in world.facts}
    new_world=World({mapping[k]:v for k,v in reversed(list(world.entities.items()))},
                    frozenset(facts),world.rules)
    new_action=Action(action.name,tuple(mapping[x] for x in action.args))
    return new_world,new_action,mapping

@pytest.mark.parametrize('seed',range(5))
def test_relabel_equivariance(model,seed):
    w,a=novel_effect_world(40_000_000+seed,kind='reverse')
    got,_=predict(model,w,a)
    renamed,ra,mapping=rename_world(w,a)
    rgot,_=predict(model,renamed,ra)
    expected={Atom(f.pred,tuple(mapping[x] for x in f.args)) for f in got.facts}
    assert rgot.facts==expected


def test_bounded_complexity():
    w,a=training_world(58)
    with pytest.raises(ValueError,match='capacity'):
        build_query(w,a,max_atoms=1)
    with pytest.raises(ValueError,match='capacity'):
        build_query(w,a,max_pairs=1)


@pytest.mark.xfail(strict=True, reason='Known ambiguous grounded add/remove collision; requires learned conflict resolution')
def test_conflicting_grounded_effects_are_not_silently_repaired(model):
    # Known failure from held-out family: do NOT silently repair it with a
    # symbolic engine; preserve as expected failure for the next research stage.
    w,a=novel_effect_world(31_000_016,kind='samepred')
    expected=reference_next(w,a)
    got,_=predict(model,w,a)
    assert Atom('shared',(a.args[0],a.args[0])) in expected.facts
    assert expected.facts==got.facts
