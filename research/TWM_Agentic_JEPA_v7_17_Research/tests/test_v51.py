import copy
from pathlib import Path
import random
import torch
import pytest
from twm_v50.data import make_graph, oracle_next
from twm_v50.model import UnifiedWorldModel
from twm_v50.train import load
from twm_v50.representation import GraphState, encode_graphs
from twm_v51.adaptive import LocalFineTunedWorldModel, LocalNeuralWorldModel, Observation
from twm_v51.experiments import world_views, external_next
from twm_v51.benchmark import symbolic_candidate, measure

ROOT=Path(__file__).resolve().parents[1]


def model():
    return load(ROOT/'checkpoints'/'jepa.pt')


def test_adaptation_observation_requires_valid_binary_state():
    g=make_graph(1)
    with pytest.raises(ValueError): Observation(g,(1,))
    with pytest.raises(ValueError): Observation(g,(2,)*len(g.bits))


def test_observations_are_restricted_to_one_world():
    m,_=model(); a=LocalFineTunedWorldModel(m)
    g=make_graph(123); a.observe(g,oracle_next(g))
    with pytest.raises(ValueError): a.observe(make_graph(124),oracle_next(make_graph(124)))


def test_adaptation_uses_external_labels_not_generator_oracle(monkeypatch):
    from twm_v50 import data
    m,_=model(); a=LocalFineTunedWorldModel(m)
    g=make_graph(4)
    a.observe(g,tuple(g.bits))
    def blow_up(*args,**kwargs): raise AssertionError('Oracle not allowed in neural adaptation')
    monkeypatch.setattr(data,'oracle_next',blow_up)
    a.fit(2)
    x,prob=a.predict(g)
    assert len(prob)==len(g.bits) and len(x.bits)==len(g.bits)


def test_base_checkpoint_not_changed_by_local_finetune():
    m,_=model()
    before={k:v.clone() for k,v in m.state_dict().items()}
    support,_=world_views(920000,law='set',support_count=6,query_count=3)
    a=LocalFineTunedWorldModel(m)
    for x,y in support: a.observe(x,y)
    a.fit(5)
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())
    assert any(not torch.equal(v,a.model.state_dict()[k]) for k,v in before.items()
               if k.startswith('edit_head.'))


def test_online_weights_change_and_target_ema_stays_frozen():
    m,_=model();a=LocalFineTunedWorldModel(m)
    s,_=world_views(920001,law='set',support_count=8,query_count=3)
    before={k:v.clone() for k,v in a.model.state_dict().items()}
    for g,y in s: a.observe(g,y)
    a.fit(4)
    assert any(not torch.equal(before[k], v) for k,v in a.model.state_dict().items()
               if k.startswith('online.'))
    assert all(torch.equal(before[k],v) for k,v in a.model.state_dict().items()
               if k.startswith('target.'))


def test_no_future_leak_into_input_encoding():
    g=make_graph(44)
    t1=(0,)*len(g.bits);t2=(1,)*len(g.bits)
    f1,e1,b1,_,mask1=encode_graphs([(g,t1)])
    f2,e2,b2,_,mask2=encode_graphs([(g,t2)])
    assert torch.equal(f1,f2) and torch.equal(e1,e2)
    assert torch.equal(mask1,mask2) and torch.equal(b1,b2)


def test_support_queries_have_distinct_configurations():
    s,q=world_views(920002,law='parity',support_count=30,query_count=20)
    sup={(x.action,x.bits) for x,_ in s}
    queries={(x.action,x.bits) for x,_ in q}
    assert len(sup)==30 and len(queries)==20 and not sup.intersection(queries)


def test_local_edit_decoder_is_genuine_ablation():
    m,_=model();a=LocalFineTunedWorldModel(m,mode='decoder')
    support,_=world_views(920003,law='set',support_count=7,query_count=3)
    prev={k:v.clone() for k,v in a.model.state_dict().items()}
    for g,y in support:a.observe(g,y)
    a.fit(3)
    assert all(torch.equal(v,a.model.state_dict()[k]) for k,v in prev.items()
               if k.startswith(('online.','transition.')))
    assert any(not torch.equal(v,a.model.state_dict()[k]) for k,v in prev.items()
               if k.startswith('edit_head.'))


def test_model_predictions_stay_permutation_equivariant_after_adaptation():
    m,_=model();a=LocalFineTunedWorldModel(m)
    support,query=world_views(920004,law='set',support_count=10,query_count=1)
    for g,y in support:a.observe(g,y)
    a.fit(4)
    g=query[0][0]
    order=list(range(len(g.bits)));random.Random(2).shuffle(order)
    gp=g.permute(order)
    result,_=a.predict(g)
    shifted,_=a.predict(gp)
    assert tuple(result.bits[i] for i in order)==shifted.bits


def test_roundtrip_adapted_checkpoint(tmp_path):
    m,_=model();a=LocalFineTunedWorldModel(m)
    support,query=world_views(920005,law='set',support_count=10,query_count=1)
    for g,y in support:a.observe(g,y)
    a.fit(6);g=query[0][0]
    output,_=a.predict(g)
    path=tmp_path/'adapter.pt';a.save(path)
    b=LocalFineTunedWorldModel.load(m,path)
    assert output.bits==b.predict(g)[0].bits


def test_autonomous_rollout_uses_predicted_state(monkeypatch):
    m,_=model();a=LocalFineTunedWorldModel(m)
    g=make_graph(920006)
    actions=[(2,0),(0,0),(2,0)]
    s=a.rollout(g,actions)
    cur=g
    for (act,actor),next_state in zip(actions,s):
        expected,_=a.predict(cur.with_action(act,actor))
        assert expected.bits==next_state.bits
        cur=next_state


def test_full_finetune_improves_known_heldout_set_cases():
    m,meta=model()
    rows=[measure(m,meta,920100+i,'set',support_count=24,
                  query_count=10,steps=30,mode='full') for i in range(4)]
    assert sum(r['adapt_exact'] for r in rows) > sum(r['base_exact'] for r in rows)


def test_symbolic_baseline_must_allow_ambiguity():
    # Unary intervention doesn't tell us anything about lamp laws.
    g=make_graph(920007)
    actor=next(i for i,t in enumerate(g.types) if t==1)
    g=g.with_action(1,actor)
    label=oracle_next(g)
    guess,prob=symbolic_candidate([(g,label)],g,confidence=.92)
    assert guess is None and prob < .92


def test_unseen_law_can_differ_from_old_law():
    counterexamples=0
    for seed in range(920020,920100):
        g=make_graph(seed,split='test')
        if external_next(g,'set')!=external_next(g,'toggle'):
            counterexamples+=1
    assert counterexamples>0


def test_neural_adapter_does_not_import_oracle_or_law_tables():
    import inspect
    import twm_v51.adaptive as module
    source=inspect.getsource(module)
    assert 'from twm_v50.data' not in source
    assert 'oracle_next(' not in source
    assert 'external_next(' not in source


def test_local_adapter_residual_can_fit_observations_without_leaking_law():
    m,_=model();a=LocalNeuralWorldModel(m)
    s,q=world_views(920111,law='clear',support_count=9,query_count=3)
    for g,y in s:a.observe(g,y)
    log=a.fit(steps=3)
    assert log['gradient_steps']==3 and a.observations==9
    assert len(a.predict(q[0][0])[0].bits)==len(q[0][0].bits)


def test_validation_gate_keeps_frozen_model_when_adaptation_fails(monkeypatch):
    from twm_v51.adaptive import ValidatedWorldAdapter
    m,meta=model()
    g=make_graph(930001)
    v=ValidatedWorldAdapter(m,threshold=meta['threshold'])
    for i in range(12):
        item=g.with_action(2,0) if i%2 else g.with_action(1,next(j for j,t in enumerate(g.types) if t==1))
        v.observe(item,oracle_next(item))
    # Conservative guard: require impossibly large gain
    v.minimum_gain=100.0
    result=v.fit(steps=3)
    assert not result['adopted'] and v.model is m


def test_calibration_observations_not_used_to_train_weights(monkeypatch):
    from twm_v51.adaptive import ValidatedWorldAdapter
    import twm_v51.adaptive as am
    m,_=model()
    v=ValidatedWorldAdapter(m)
    g=make_graph(930002)
    for i in range(12):
        v.observe(g.with_action(2,0),oracle_next(g.with_action(2,0)))
    counts=[]
    original=am.LocalFineTunedWorldModel.fit
    def probe(obj,steps=35):
        counts.append(obj.observations)
        return original(obj,steps=steps)
    monkeypatch.setattr(am.LocalFineTunedWorldModel,'fit',probe)
    result=v.fit(steps=1)
    assert counts == [8] and result['calibration_observations']==4


def test_validation_gate_rejects_too_few_observations():
    from twm_v51.adaptive import ValidatedWorldAdapter
    m,_=model();v=ValidatedWorldAdapter(m)
    with pytest.raises(ValueError):v.fit(steps=2)


def test_noisy_measurements_not_guaranteed_safe():
    # Regression: this algorithm is NOT a calibrated noise-robust meta-learner.
    # Users should be told not to trust it on noisy external records.
    s,_=world_views(940000,law='set',support_count=24,noise=.05)
    assert len(s)==24


def test_majority_repeated_sensors_recovers_single_error():
    from twm_v51.adaptive import majority_observations
    g=make_graph(950000)
    truth=oracle_next(g)
    bad=list(truth); bad[0]^=1
    measurements=[Observation(g,truth),Observation(g,tuple(bad)),Observation(g,truth)]
    aggregated=majority_observations(measurements)
    assert len(aggregated)==1 and aggregated[0].after==truth


def test_majority_refuses_ties_or_insufficient_measurements():
    from twm_v51.adaptive import majority_observations
    g=make_graph(950001)
    a=Observation(g,(0,)*len(g.bits)); b=Observation(g,(1,)*len(g.bits))
    with pytest.raises(ValueError):majority_observations([a,b],minimum_repeats=2)
    with pytest.raises(ValueError):majority_observations([a],minimum_repeats=3)
