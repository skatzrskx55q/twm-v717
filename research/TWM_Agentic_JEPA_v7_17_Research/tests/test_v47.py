"""v4.7 guards against false invariance regressions and real label leaks."""
from pathlib import Path
import random
import torch
from twm.schema import Action,Atom,World
from twm_v23.types import Demonstration
from twm_v46.data import sample_task
from twm_v47.model import load,transition_predict
from twm_v47.qa import rename_task,matching_prediction,run_suite

WEIGHTS=Path(__file__).resolve().parents[1]/'checkpoints/twm_v46_graph.pt'


def test_exact_predicate_rename_reproduces_historical_seed():
    t=sample_task(random.Random(937),depth=4,arity=4,effects=1,noise_edits=False)
    model=load(WEIGHTS)
    reference=transition_predict(model,t.demo,t.target,t.action)
    assert reference.status=='predicted'
    for seed in (1,2,3,12,91,47001,991337):
        d,w,a,e,p=rename_task(t,seed,rename_entities=False)
        probe=transition_predict(model,d,w,a)
        assert matching_prediction(reference,probe,e,p), f'rename seed {seed}: {probe.status}'


def test_structural_equivariance_many_worlds():
    model=load(WEIGHTS)
    tasks=[]
    rng=random.Random(47071)
    for depth in (1,2,3,4,6,7):
        for arity in (2,3,4):
            tasks.append(sample_task(rng,depth=depth,arity=arity,effects=rng.choice((1,2)),decoy=(depth==4)))
    records=run_suite(model,tasks,variants=4,seed=47527)
    assert len(records)==72
    assert all(x['same'] for x in records),[x for x in records if not x['same']][:5]


def test_refusal_and_negative_modes_invariant():
    model=load(WEIGHTS);rng=random.Random(47918)
    tasks=[sample_task(rng,depth=depth,arity=arity,mode=mode)
           for mode in ('broken','ambiguous','mismatched')
           for arity in (2,3,4) for depth in (2,4)]
    records=run_suite(model,tasks,variants=3,seed=47528)
    assert len(records)==54
    assert all(x['same'] for x in records),[x for x in records if not x['same']][:5]


def test_demo_source_action_is_not_target_action():
    t=sample_task(random.Random(937),depth=4,arity=4,effects=1,noise_edits=False)
    model=load(WEIGHTS)
    malformed=Demonstration(t.demo.before,t.action,t.demo.after)
    result=transition_predict(model,malformed,t.target,t.action)
    assert result.status=='abstained'
    assert result.world.facts==t.target.facts
    assert result.diagnostics['reason']=='invalid_input'
    assert 'Missing entity' in result.diagnostics['detail']


def test_explicit_action_name_validation():
    t=sample_task(random.Random(891),depth=2,arity=2,effects=1)
    model=load(WEIGHTS)
    malformed=Demonstration(t.demo.before,Action('another_action',t.demo.action.args),t.demo.after)
    p=transition_predict(model,malformed,t.target,t.action)
    assert p.status=='abstained' and p.world.facts==t.target.facts
    assert p.diagnostics['reason']=='invalid_input'


def test_inconsistent_world_and_role_signature_refuses():
    t=sample_task(random.Random(892),depth=2,arity=2,effects=1)
    model=load(WEIGHTS)
    mismatched=Action(t.action.name,t.action.args+('unknown',))
    p=transition_predict(model,t.demo,t.target,mismatched)
    assert p.status=='abstained' and p.diagnostics['reason']=='invalid_input'
    inconsistent=World(dict(t.demo.before.entities),t.demo.before.facts,{})
    inconsistent.entities.pop(t.demo.action.args[0])
    d=Demonstration(inconsistent,t.demo.action,t.demo.after)
    p=transition_predict(model,d,t.target,t.action)
    assert p.status=='abstained' and p.world.facts==t.target.facts


def test_logits_are_predicate_label_invariant_not_just_decision():
    model=load(WEIGHTS)
    t=sample_task(random.Random(937),depth=4,arity=4,effects=1,noise_edits=False)
    first=model(t.demo,t.target,t.action)
    for seed in (13,31,101):
        d,w,a,_,_=rename_task(t,seed,rename_entities=False)
        second=model(d,w,a)
        assert torch.equal(first['scores'],second['scores'])
        assert torch.equal(first['gate'],second['gate'])
        assert torch.equal(first['evidence'],second['evidence'])
