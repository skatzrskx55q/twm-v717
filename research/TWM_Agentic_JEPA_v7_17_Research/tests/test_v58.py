"""v5.8 regression and semantic-boundary tests. Source-only neural inference.
Gold labels are used only in TESTS, not neural runtime.
"""
import ast
from itertools import product
from pathlib import Path
import pytest
import torch
from twm.schema import Atom, World
from twm_v56.pair_teacher import reference_next_pair
from twm_v56.pair_scenarios import key_door_world,relational_effect_world
from twm_v57.train import extra_distractors
from twm_v58.train import permutation_world,true_pair_labels
from twm_v58.evaluate import load_models,test_story as audit_story
from twm_v58.pair_verifier import select_pairs,predict_verified,score_pairs

@pytest.fixture(scope='module')
def models():
    torch.set_num_threads(1)
    return load_models(11,60,7)

@pytest.mark.parametrize('edges', [0,1,3,6,12])
def test_joint_retrieval_preserves_world(models,edges):
    t,r,v=models
    w,a=permutation_world(88_001+edges,keys=12,doors=12,edges=edges)
    p,m=predict_verified(t,r,v,w,a,max_per_role=32)
    gold=reference_next_pair(w,a)
    assert p.facts==gold.facts
    assert m['retained_pairs'] <=m['screened_pairs']
    if edges==1:assert m['retained_pairs']<m['screened_pairs']

@pytest.mark.parametrize('s', [11,12,13])
def test_three_initializations(s):
    t,r,v=load_models(s,60+s-11,7+s-11)
    w,a=permutation_world(88_200,keys=12,doors=12,edges=1)
    p,m=predict_verified(t,r,v,w,a,max_per_role=32)
    assert p.facts==reference_next_pair(w,a).facts

@pytest.mark.parametrize('family', ['pair','swapped','quad','alias'])
def test_effect_families(models,family):
    t,r,v=models
    w,a=relational_effect_world(88_300+len(family),family=family)
    p,m=predict_verified(t,r,v,w,a,max_per_role=32)
    assert p.facts==reference_next_pair(w,a).facts

def test_object_order_and_distractors(models):
    t,r,v=models
    w,a=key_door_world(88_400,keys=5,doors=5)
    w=extra_distractors(w,88_400,60)
    gold=reference_next_pair(w,a)
    first,_=predict_verified(t,r,v,w,a)
    shuffled=World(dict(reversed(list(w.entities.items()))),w.facts,w.rules)
    second,_=predict_verified(t,r,v,shuffled,a)
    assert gold.facts==first.facts==second.facts

def test_pair_true_recall(models):
    t,r,v=models
    w,a=permutation_world(88_510,keys=12,doors=12,edges=1)
    chosen,m=select_pairs(v,r,w,a,max_per_role=32)
    entities=tuple(sorted(w.entities))
    truth={p for p in product(entities,repeat=2) if true_pair_labels(w,a,(p,))[0]>0}
    assert truth.issubset(set(chosen))
    assert len(chosen)<len(m['roles'][0])*len(m['roles'][1])

def test_hard_capacity_refusal(models):
    t,r,v=models
    w,a=permutation_world(88_620,keys=20,doors=20,edges=2)
    with pytest.raises(ValueError,match='capacity'):
        select_pairs(v,r,w,a,max_per_role=32,max_joint_pairs=16)

def test_manual_uncertainty_abstention(models):
    t,r,v=models
    w,a=permutation_world(88_700,keys=12,doors=12,edges=1)
    with pytest.raises(ValueError,match='abstention'):
        select_pairs(v,r,w,a,max_per_role=32,uncertainty_margin=100.,max_uncertain=0)

def test_autonomous_history(models):
    s=audit_story(models,cycles=12)
    assert s['exact']==s['total']==32
    assert s['reference_changes']>=20

def test_neural_runtime_has_no_teacher_import():
    import twm_v58.pair_verifier as pv
    p=Path(pv.__file__)
    tree=ast.parse(p.read_text())
    imports=[node.module for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)]
    assert not any('teacher' in str(mod) for mod in imports)
    assert 'true_pair_labels' not in p.read_text()
