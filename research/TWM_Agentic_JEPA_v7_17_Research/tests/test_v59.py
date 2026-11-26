"""v5.9: sparse retrieval constraints, regression and semantic boundary."""
import ast
from dataclasses import replace
from pathlib import Path
import pytest
import torch
from twm.schema import Atom,World
from twm_v56.pair_teacher import reference_next_pair
from twm_v58.evaluate import load_models
from twm_v58.train import permutation_world
from twm_v56.pair_scenarios import key_door_world,relational_effect_world
from twm_v56.pair_world import PairRule
from twm_v59.edge_retrieval import (
    seed_pairs,select_sparse_pairs,predict_sparse_edges,
    UnsupportedSparseBinding,CandidateCapacityExceeded)
from twm_v59.evaluate import autonomous_story

@pytest.fixture(scope='module')
def models():
    torch.set_num_threads(1)
    return load_models(11,60,7)

@pytest.mark.parametrize('edges',[0,1,3,6,12])
def test_sparse_dense_and_zero(models,edges):
    t,_,v=models
    w,a=permutation_world(94_000_000+edges,keys=12,doors=12,edges=edges)
    got,meta=predict_sparse_edges(t,v,w,a)
    assert got.facts==reference_next_pair(w,a).facts
    assert meta['screened_pairs']<=meta['entity_square_baseline']
    if edges==1:assert meta['screened_pairs']<meta['entity_square_baseline']/2

@pytest.mark.parametrize('seed',[11,12,13])
def test_independent_weights(seed):
    t,_,v=load_models(seed,60+seed-11,7+seed-11)
    w,a=permutation_world(94_000_123,keys=18,doors=18,edges=1)
    got,_=predict_sparse_edges(t,v,w,a)
    assert got.facts==reference_next_pair(w,a).facts

@pytest.mark.parametrize('family',['pair','swapped','quad','alias'])
def test_effect_templates(models,family):
    t,_,v=models
    w,a=relational_effect_world(94_001_002,family=family)
    got,_=predict_sparse_edges(t,v,w,a)
    assert got.facts==reference_next_pair(w,a).facts

def test_permutation_invariance(models):
    t,_,v=models
    w,a=key_door_world(94_002_000,keys=8,doors=8)
    ordered=World(dict(reversed(tuple(w.entities.items()))),w.facts,w.rules)
    a1,_=predict_sparse_edges(t,v,w,a)
    a2,_=predict_sparse_edges(t,v,ordered,a)
    assert a1.facts==a2.facts==reference_next_pair(w,a).facts

def test_fails_closed_without_joint_role_relation(models):
    t,_,v=models
    w,a=key_door_world(94_004_000)
    rule=w.rules[a.name]
    cond=tuple(c for c in rule.conditions if not all(f in c.args for f in rule.free_vars))
    new=World(w.entities,w.facts,{a.name:replace(rule,conditions=cond)})
    with pytest.raises(UnsupportedSparseBinding,match='anchor'):
        seed_pairs(new,a)
    with pytest.raises(UnsupportedSparseBinding,match='anchor'):
        predict_sparse_edges(t,v,new,a)

def test_capacity_refuses_without_truncating(models):
    t,_,v=models
    w,a=permutation_world(94_005_000,keys=12,doors=12,edges=12)
    with pytest.raises(CandidateCapacityExceeded,match='capacity'):
        seed_pairs(w,a,max_seeds=5)
    with pytest.raises(CandidateCapacityExceeded,match='capacity'):
        predict_sparse_edges(t,v,w,a,max_screened=5)

def test_zero_candidates_with_no_op_is_neural(models):
    t,_,v=models
    w,a=permutation_world(94_006_000,keys=4,doors=5,edges=0)
    got,meta=predict_sparse_edges(t,v,w,a)
    assert got.facts==reference_next_pair(w,a).facts
    assert meta['retained_pairs']>=1

def test_long_autonomous_story(models):
    r=autonomous_story(models,cycles=25)
    assert r['exact_steps']==r['steps']==58
    assert r['true_changes']>35

def test_no_teacher_imports_or_cartesian_in_runtime():
    import twm_v59.edge_retrieval as module
    text=Path(module.__file__).read_text()
    t=ast.parse(text)
    mods=[node.module or '' for node in ast.walk(t) if isinstance(node,ast.ImportFrom)]
    assert not any('teacher' in mod or 'reference' in mod for mod in mods)
    assert 'itertools' not in text
    assert 'product(' not in text
