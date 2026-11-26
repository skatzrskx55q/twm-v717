"""v3.9 cross-world regressions. Synthetic truth is used in tests ONLY."""
from functools import lru_cache
import pytest
import torch
from twm.schema import Atom,Action
from twm_v38.model import MODES
from twm_v39.data import make_transfer
from twm_v39.model import load
from twm_v39.baselines import predict as symbolic_predict

@lru_cache(maxsize=1)
def model():
    torch.set_num_threads(1)
    return load()

@pytest.mark.parametrize('hops',[2,4,7,9])
def test_binary_cross_world(hops):
    task=make_transfer(903000+hops,hops=hops,mode=(True,True,True),family='binary')
    out=model().predict(task.observations,task.target,task.action,task.contexts)
    assert out.status=='complete'
    assert out.world.facts==task.truth.facts
    assert not any(x.startswith('object_') for atom in out.world.facts for x in atom.args)

@pytest.mark.parametrize('arity',['ternary','quaternary'])
def test_unseen_relation_arity(arity):
    task=make_transfer(903211,hops=5,mode=(True,True,True),family=arity)
    out=model().predict(task.observations,task.target,task.action,task.contexts)
    assert out.status=='complete' and out.world.facts==task.truth.facts

@pytest.mark.parametrize('family',['broken','tied','reversed'])
def test_unidentifiable_endpoint_abstains(family):
    task=make_transfer(903733,hops=4,mode=(True,True,True),family=family)
    out=model().predict(task.observations,task.target,task.action,task.contexts)
    assert out.status=='partial_abstention'
    assert out.abstained and out.applied==0


def test_counterfactual_contexts():
    seed=903550
    for context in [(True,False,False),(True,True,False),(True,False,True),(True,True,True)]:
        task=make_transfer(seed,hops=5,mode=context,family='binary')
        out=model().predict(task.observations,task.target,task.action,task.contexts)
        assert out.status=='complete' and out.world.facts==task.truth.facts


def test_action_signature_mismatch():
    task=make_transfer(903660,hops=3)
    with pytest.raises(ValueError,match='Action signature'):
        model().predict(task.observations,task.target,Action('other',task.action.args),task.contexts)


def test_rejects_ambiguous_context():
    task=make_transfer(903773,hops=3)
    pred=task.contexts[0]
    facts=set(task.target.facts)|{Atom(pred,(task.correct_effect_target,)),Atom(pred,(task.action.args[0],))}
    with pytest.raises(ValueError,match='Ambiguous target context'):
        model().predict(task.observations,task.target.with_facts(facts),task.action,task.contexts)


def test_ablations_explain_dependency():
    task=make_transfer(903333,hops=6,mode=(True,False,False))
    good=model().predict(task.observations,task.target,task.action,task.contexts)
    assert good.status=='complete' and good.world.facts==task.truth.facts
    all_effects=model().predict(task.observations,task.target,task.action,task.contexts,disable_causal=True)
    assert all_effects.world.facts!=task.truth.facts


def test_without_graph_binder_loses_remote_effects():
    task=make_transfer(903334,hops=6,mode=(True,True,True))
    out=model().predict(task.observations,task.target,task.action,task.contexts,disable_graph=True)
    assert out.status=='partial_abstention'
    assert out.world.facts!=task.truth.facts


def test_symbolic_strong_baseline():
    task=make_transfer(903321,hops=7,mode=(True,False,True),family='quaternary')
    out=symbolic_predict(task.observations,task.target,task.action,task.contexts)
    assert out.status=='complete' and out.world.facts==task.truth.facts


def test_missing_interventions_can_report_insufficient():
    task=make_transfer(903893,hops=3)
    strict=load()
    strict.require_full_evidence=True
    out=strict.predict((task.observations[0],task.observations[-1]),task.target,task.action,task.contexts)
    assert out.status=='insufficient_interventions' and out.world.facts==task.target.facts


def test_inference_does_not_import_oracle_or_truth_table():
    import inspect,twm_v39.model as m
    source=inspect.getsource(m)
    assert 'from .data import' not in source and 'from twm_v39.data import' not in source
    assert 'from twm_v38.model import MODES, TABLE' not in source
    assert 'TABLE[j]' not in source
