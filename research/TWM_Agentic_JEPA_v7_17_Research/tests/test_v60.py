"""Structural-retrieval correctness and no symbolic-effect execution in v6.0."""
import ast
from pathlib import Path
from dataclasses import replace
import pytest
import torch
from twm.schema import World
from twm_v56.pair_teacher import reference_next_pair
from twm_v58.evaluate import load_models
from twm_v59.edge_retrieval import UnsupportedSparseBinding,CandidateCapacityExceeded,seed_pairs
from twm_v60.factorized_retrieval import factorized_seeds,predict_factorized
from twm_v60.scenarios import independent_world,counterfactual_rules

@pytest.fixture(scope='module')
def models():
    torch.set_num_threads(1)
    return load_models(11,60,7)

@pytest.mark.parametrize('family',['basic','reverse','quad','pair_effect'])
@pytest.mark.parametrize('seed',[131000001,131000002,131000003])
def test_independent_and_chain(models,family,seed):
    t,_,v=models
    world,action=independent_world(seed,family=family,keys=5,doors=5)
    with pytest.raises(UnsupportedSparseBinding):seed_pairs(world,action)
    pairs,stats=factorized_seeds(world,action)
    got,meta=predict_factorized(t,v,world,action)
    assert meta['candidate_strategy']=='factorized_independent_roles'
    assert len(pairs)<=len(world.entities)**2
    assert got.facts==reference_next_pair(world,action).facts

@pytest.mark.parametrize('seed',[131000030,131000031,131000032])
def test_counterfactual(models,seed):
    t,_,v=models
    (w,a),(changed,b)=counterfactual_rules(seed)
    left,_=predict_factorized(t,v,w,a)
    right,_=predict_factorized(t,v,changed,b)
    assert left.facts==reference_next_pair(w,a).facts
    assert right.facts==reference_next_pair(changed,b).facts
    assert left.facts!=right.facts


def test_capacity_refuses_not_truncates(models):
    t,_,v=models
    w,a=independent_world(131000070,keys=12,doors=12,keep_prob=1)
    with pytest.raises(CandidateCapacityExceeded,match='capacity'):
        factorized_seeds(w,a,max_pairs=5)
    with pytest.raises(CandidateCapacityExceeded):
        predict_factorized(t,v,w,a,max_screened=5)


def test_zero_positive_role_is_neural_noop(models):
    t,_,v=models
    w,a=independent_world(131000071,keys=4,doors=4,keep_prob=0)
    got,meta=predict_factorized(t,v,w,a)
    assert meta['fallback_used']
    assert got.facts==reference_next_pair(w,a).facts


def test_permutation_invariance(models):
    t,_,v=models
    w,a=independent_world(131000072,keys=6,doors=7)
    rev=World(dict(reversed(list(w.entities.items()))),w.facts,w.rules)
    one,_=predict_factorized(t,v,w,a)
    other,_=predict_factorized(t,v,rev,a)
    assert one.facts==other.facts==reference_next_pair(w,a).facts


def test_joint_anchor_preserves_v59(models):
    from twm_v58.train import permutation_world
    t,_,v=models
    w,a=permutation_world(131000073,keys=10,doors=10,edges=2)
    x,meta=predict_factorized(t,v,w,a)
    assert meta['candidate_strategy']=='observed_joint_anchor'
    assert x.facts==reference_next_pair(w,a).facts


def test_no_teacher_or_reference_in_runtime():
    import twm_v60.factorized_retrieval as m
    source=Path(m.__file__).read_text();tree=ast.parse(source)
    imports=[n.module or '' for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
    assert not any('teacher' in i or 'reference' in i for i in imports)
    assert 'reference_next_pair' not in source
