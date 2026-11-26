"""v5.7: learned sparse proposals and explicit capacity/failure guards."""
from pathlib import Path
import inspect
from dataclasses import replace
import pytest
import torch
from twm.schema import Atom,Action,World
from twm_v56.model import FinalFactModel
from twm_v56.pair_teacher import reference_next_pair
from twm_v56.pair_scenarios import key_door_world,relational_effect_world,cyclic_story
from twm_v56.pair_eval import changed_law_pair,reversed_conditions_world
from twm_v56.pair_inference import build_pair_query
from twm_v56.pair_world import PairRule
from twm_v54.teacher import reference_next
from twm_v57.train import extra_distractors,teacher_unary_labels
from twm_v57.retriever import RoleRetriever,propose_adaptive,propose_bindings
from twm_v57.sparse_inference import predict_sparse,rollout_mixed,build_sparse_pair_query
import twm_v57.retriever as runtime_retriever
import twm_v57.sparse_inference as runtime_sparse

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module',params=(60,61,62))
def models(request):
    torch.set_num_threads(1)
    m=FinalFactModel()
    m.load_state_dict(torch.load(ROOT/f'checkpoints/v56_seed{request.param}.pt',
                                 weights_only=True,map_location='cpu')['state_dict'])
    m.eval()
    r=RoleRetriever()
    r.load_state_dict(torch.load(ROOT/f'checkpoints/v57_retriever_seed{request.param-53}.pt',
                                 weights_only=True,map_location='cpu')['state_dict'])
    return m,r.eval()


def test_runtime_has_no_teacher_or_precomputed_partial_labels():
    for module in (runtime_retriever,runtime_sparse):
        src=inspect.getsource(module)
        assert 'from .train' not in src
        assert 'from .pair_teacher' not in src
        assert 'reference_next_pair(' not in src
        assert 'teacher_unary_labels(' not in src
        assert 'ground(' not in src

@pytest.mark.parametrize('family',('pair','swapped','quad','alias'))
@pytest.mark.parametrize('offset',range(5))
def test_sparse_new_relational_effects(models,family,offset):
    m,r=models
    w,a=relational_effect_world(120_000_000+offset,family=family)
    pred,meta=predict_sparse(m,r,w,a,budget=6)
    assert pred.facts==reference_next_pair(w,a).facts
    assert meta['proposed_bindings']<=36

@pytest.mark.parametrize('offset',range(5))
def test_87_entities(models,offset):
    m,r=models
    seed=121_000_000+offset
    w,a=key_door_world(seed)
    w=extra_distractors(w,seed,80)
    assert len(w.entities)==87
    pred,meta=predict_sparse(m,r,w,a,adaptive=True)
    assert pred.facts==reference_next_pair(w,a).facts
    assert meta['proposed_bindings']<=36

@pytest.mark.parametrize('offset',range(5))
def test_crowded_adaptive_25_entities(models,offset):
    m,r=models
    w,a=key_door_world(122_000_000+offset,keys=12,doors=12)
    got,meta=predict_sparse(m,r,w,a,adaptive=True)
    assert len(w.entities)==25
    assert got.facts==reference_next_pair(w,a).facts
    assert meta['proposed_bindings'] < len(w.entities)**2


def test_six_candidate_limit_is_a_real_negative_result(models):
    m,r=models
    w,a=key_door_world(113_400_000,keys=12,doors=12)
    fixed,_=predict_sparse(m,r,w,a,budget=6)
    adaptive,_=predict_sparse(m,r,w,a,adaptive=True)
    expected=reference_next_pair(w,a)
    assert fixed.facts!=expected.facts
    assert adaptive.facts==expected.facts


def test_adaptive_capacity_refuses_dense_world(models):
    m,r=models
    w,a=key_door_world(113_400_000,keys=25,doors=25)
    with pytest.raises(ValueError,match='exceed capacity'):
        predict_sparse(m,r,w,a,adaptive=True,max_per_role=16)


def test_counterfactual_effects(models):
    m,r=models
    for offset in range(5):
        (w,a),(v,b)=changed_law_pair(123_000_000+offset)
        ga=reference_next_pair(w,a);gb=reference_next_pair(v,b)
        pa,_=predict_sparse(m,r,w,a,adaptive=True)
        pb,_=predict_sparse(m,r,v,b,adaptive=True)
        assert pa.facts==ga.facts and pb.facts==gb.facts


def test_24_step_autonomous_story(models):
    m,r=models
    w,actions=cyclic_story(cycles=8)
    predictions=rollout_mixed(m,r,w,actions,adaptive=True)
    for action,pred in zip(actions,predictions):
        gold=reference_next_pair(w,action) if isinstance(w.rules[action.name],PairRule) else reference_next(w,action)
        assert pred.facts==gold.facts
        w=gold
    assert len(predictions)==24


def test_relabel_objects_equivariance(models):
    m,r=models
    w,a=relational_effect_world(124_000_001,family='pair')
    pred,_=predict_sparse(m,r,w,a,adaptive=True)
    mapper={k:'zz_'+str(idx) for idx,k in enumerate(reversed(sorted(w.entities)))}
    renamed=World({mapper[k]:v for k,v in w.entities.items()},
        frozenset(Atom(f.pred,tuple(mapper[z] for z in f.args)) for f in w.facts),w.rules)
    anew=Action(a.name,tuple(mapper[z] for z in a.args))
    other,_=predict_sparse(m,r,renamed,anew,adaptive=True)
    assert other.facts==frozenset(Atom(f.pred,tuple(mapper[z] for z in f.args))
                                     for f in pred.facts)


def test_no_all_pairs_created_when_retrieving(models):
    m,r=models
    w,a=key_door_world(125_000_001,keys=5,doors=5)
    old=build_pair_query(w,a)
    pred,meta=predict_sparse(m,r,w,a,budget=6)
    assert len(old.pointer.entities)==121
    assert meta['proposed_bindings']==36
    assert meta['proposed_bindings']<len(old.pointer.entities)


def test_invalid_binding_and_max_pairs(models):
    m,r=models
    w,a=key_door_world(126_000_001)
    with pytest.raises(ValueError,match='known entity pairs'):
        build_sparse_pair_query(w,a,[('not_an_entity','something')])
    with pytest.raises(ValueError,match='capacity'):
        build_sparse_pair_query(w,a,[tuple(sorted(w.entities)[:2])],max_pairs=1)


def test_100_step_autonomous_story(models):
    m,r=models
    w,actions=cyclic_story(cycles=46)
    results=rollout_mixed(m,r,w,actions,adaptive=True)
    changes=0
    for act,pred in zip(actions,results):
        nxt=reference_next_pair(w,act) if isinstance(w.rules[act.name],PairRule) else reference_next(w,act)
        changes+=int(nxt.facts!=w.facts)
        assert pred.facts==nxt.facts
        w=nxt
    assert len(actions)==100 and changes==98


def test_learned_proposals_beat_name_order_with_early_decoys(models):
    m,r=models
    w,a=key_door_world(128_000_000)
    decoys={f'000_decoy_{i}':'entity' for i in range(35)}
    w=World({**w.entities,**decoys},w.facts,w.rules)
    pred,meta=predict_sparse(m,r,w,a,adaptive=True)
    assert pred.facts==reference_next_pair(w,a).facts
    assert meta['proposed_bindings']<len(w.entities)**2
