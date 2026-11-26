"""v4.8 graph OOD / refusal / invariance regression checks."""
from pathlib import Path
import inspect,random
import torch
import pytest
from twm.schema import Atom
from twm_v47.qa import rename_task,matching_prediction
from twm_v48.data import graph_shift_task,MODES
from twm_v48.model import load,transition_predict
from twm_v48.benchmark import symbolic_bounded_walker
from twm_v48.train import TRAIN_MODES

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'checkpoints/twm_v46_graph.pt'
NEW=ROOT/'checkpoints/twm_v48_graph.pt'

@pytest.fixture(scope='module')
def models():
    torch.set_num_threads(1)
    return load(OLD),load(OLD,hops=18),load(NEW)


def test_shift_generator_includes_long_reused_relations_without_shortcut():
    t=graph_shift_task(random.Random(123487),'homogeneous',depth=12,arity=2,
                       noise_edits=False,effects=1)
    shared=set(a.pred for a in t.demo.before.facts)&set(a.pred for a in t.target.facts)
    assert len(shared)==1
    assert next(iter(shared)).startswith('reused_relation_')
    assert all('circle_back' not in a.pred for a in t.demo.before.facts)
    assert len(t.source_to_target)==13
    assert len(t.expected.facts-t.target.facts)==1
    assert not (t.demo.after.facts-t.demo.before.facts)&t.target.facts


def test_shift_modes_are_distinct_observed_structures():
    for mode in MODES:
        t=graph_shift_task(random.Random(823),mode,depth=4,arity=3,effects=1)
        assert t.demo.before.entities!=t.target.entities
        assert t.demo.action.args[0] in t.demo.before.entities
        assert t.action.args[0] in t.target.entities
        if t.mode=='valid':
            assert len(t.expected.facts-t.target.facts)==1
        else:
            assert t.expected.facts==t.target.facts


def test_deeper_computation_extends_frozen_model_without_retraining(models):
    old,deeper,_=models
    assert old.hops==9 and deeper.hops==18
    assert all(torch.equal(old.state_dict()[k],deeper.state_dict()[k]) for k in old.state_dict())
    for i in range(3):
        t=graph_shift_task(random.Random(12010+i),'homogeneous',depth=12,arity=2,
                           noise_edits=False,effects=1)
        p9=transition_predict(old,t.demo,t.target,t.action)
        p18=transition_predict(deeper,t.demo,t.target,t.action)
        assert p9.status!='predicted'  # real depth limit on held-out chain
        assert p18.status=='predicted' and p18.world.facts==t.expected.facts


@pytest.mark.parametrize('mode', ['cycle','diamond','shortcuts','decoy_cycle','target_clutter','hybrid',
                                   'homogeneous_cycle','homogeneous_diamond'])
def test_deep_pretrained_transfer(models,mode):
    _,m,_=models
    t=graph_shift_task(random.Random(20480),mode,depth=8,arity=4,
                       distractors=4,effects=1,noise_edits=True)
    p=transition_predict(m,t.demo,t.target,t.action)
    assert p.status=='predicted' and p.world.facts==t.expected.facts
    assert all(a.pred!='incidental' for a,s in p.changes)


@pytest.mark.parametrize('mode',['broken_cycle','ambiguous_cycle'])
def test_safe_refusal_on_negative_graph_shift(models,mode):
    _,m,_=models
    for i in range(3):
        t=graph_shift_task(random.Random(20800+i),mode,depth=8,arity=2,effects=1)
        p=transition_predict(m,t.demo,t.target,t.action)
        assert p.status in ('unchanged','abstained')
        assert p.world.facts==t.target.facts


def test_relation_and_entity_renaming_equivariance(models):
    _,m,_=models
    tasks=[graph_shift_task(random.Random(21200+i),mode,depth=8,arity=2,effects=1)
           for i,mode in enumerate(('cycle','hybrid','homogeneous','ambiguous_cycle'))]
    for i,t in enumerate(tasks):
        reference=transition_predict(m,t.demo,t.target,t.action)
        for j in range(4):
            demo,target,action,ent,pred=rename_task(t,31000+i*40+j)
            probe=transition_predict(m,demo,target,action)
            assert matching_prediction(reference,probe,ent,pred)


def test_symbolic_comparator_uses_visible_facts_without_hidden_mapping():
    t=graph_shift_task(random.Random(48030),'homogeneous',depth=12,arity=2,effects=1)
    status,facts=symbolic_bounded_walker(t.demo,t.target,t.action,hops=18)
    assert status=='predicted' and facts==t.expected.facts
    import twm_v48.model as inference
    src=inspect.getsource(inference)
    assert 'from .data' not in src
    assert 'source_to_target' not in src
    assert 'expected' not in src


def test_no_changes_for_invalid_action_contract(models):
    _,m,_=models
    t=graph_shift_task(random.Random(91243),'cycle',depth=4,arity=3,effects=1)
    from twm.schema import Action
    invalid=Action(t.action.name,('unseen_node',))
    p=transition_predict(m,t.demo,t.target,invalid)
    assert p.status=='abstained' and p.world.facts==t.target.facts
    assert p.diagnostics['reason']=='invalid_input'


def test_v48_trained_checkpoint_is_real_and_distinct(models):
    old,deep,tuned=models
    assert tuned.hops==18
    assert any(not torch.equal(deep.state_dict()[k],tuned.state_dict()[k]) for k in deep.state_dict())
    assert NEW.exists() and NEW.stat().st_size>1000
    assert 'ambiguous_cycle' in TRAIN_MODES
