"""v4.0 regressions: held-out XOR, partial evidence, neural grounding, no oracle."""
from functools import lru_cache
import inspect
import pytest
import torch
from twm_v38.model import MODES
from twm_v39.data import make_transfer
from twm_v40.benchmark import heldout_task
from twm_v40.model import OpenLawNet,collect,load,load_net

@lru_cache(maxsize=1)
def predictor():
    torch.set_num_threads(1)
    return load()

@pytest.mark.parametrize('law',['xor','xnor'])
@pytest.mark.parametrize('mode',[MODES[1],MODES[4],MODES[7]])
def test_heldout_boolean_law_full_evidence(law,mode):
    task=heldout_task(40401,4,mode,'binary',law)
    result=predictor().predict(task.observations,task.target,task.action,task.contexts,attempted=mode[0])
    assert result.status=='complete'
    assert result.world.facts==task.truth.facts
    assert result.diagnostics['catalog_mismatch_probability']
    assert all(p>.9 for p in result.diagnostics['catalog_mismatch_probability'])

@pytest.mark.parametrize('family',['ternary','quaternary','fork'])
def test_new_law_remote_effect_in_heldout_graph(family):
    task=heldout_task(40411,5,(True,False,False),family,'xor')
    result=predictor().predict(task.observations,task.target,task.action,task.contexts)
    assert result.status=='complete' and result.world.facts==task.truth.facts

@pytest.mark.parametrize('k',[2,4,6,7])
def test_absent_mode_never_hallucinates(k):
    task=heldout_task(40422,4,MODES[7],'binary','xor')
    result=predictor().predict(task.observations[:k],task.target,task.action,task.contexts)
    assert result.status=='insufficient_evidence'
    assert result.world.facts==task.target.facts


def test_observation_permutation_invariance():
    task=heldout_task(40422,4,MODES[7],'binary','xor')
    a=collect(task.observations,task.contexts)
    b=collect(list(reversed(task.observations)),task.contexts)
    assert a.templates==b.templates
    assert torch.equal(a.features,b.features)


def test_test_laws_absent_from_training():
    from twm_v40.train import XOR,XNOR,UNKNOWN,CATALOG
    assert XOR not in UNKNOWN and XNOR not in UNKNOWN
    assert XOR not in CATALOG and XNOR not in CATALOG


def test_known_family_not_marked_inconsistent():
    t=make_transfer(40500,hops=4,mode=(True,True,True))
    out=predictor().predict(t.observations,t.target,t.action,t.contexts)
    assert out.status=='complete'
    assert out.world.facts==t.truth.facts
    assert all(p<.5 for p in out.diagnostics['catalog_mismatch_probability'])


def test_partial_empirical_law_exposes_unmeasured_modes():
    t=heldout_task(40513,4,MODES[7],'binary','xor')
    data=predictor().propose_hypotheses(t.observations[:6],t.contexts)
    assert len(data)==3
    assert all(len(h['neural_probs'])==8 for h in data)
    assert all(h['measured_outcomes'][7] is None for h in data)
    assert all(h['observed_counts'][7]==0 for h in data)


def test_planner_requests_unobserved_mode():
    t=heldout_task(40513,4,MODES[7],'binary','xor')
    mode=predictor().propose_probe(t.observations[:6],t.contexts)
    assert mode in MODES[6:]
    assert mode not in MODES[:6]


def test_planner_only_uses_allowed_modes():
    t=heldout_task(40513,4,MODES[7],'binary','xor')
    assert predictor().propose_probe(t.observations[:4],t.contexts,allowed=[MODES[7]])==MODES[7]
    assert predictor().propose_probe(t.observations[:4],t.contexts,allowed=[]) is None


def test_ambiguous_endpoint_abstains():
    t=heldout_task(40516,4,MODES[7],'tied','xor')
    result=predictor().predict(t.observations,t.target,t.action,t.contexts)
    assert result.status=='partial_abstention'
    assert result.world.facts==t.target.facts


def test_weights_are_real_neural_parameters():
    model=load_net('checkpoints/twm_v40_open_law.pt')
    assert sum(p.numel() for p in model.parameters())>1000
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_no_ground_truth_logic_imported_into_prediction():
    import twm_v40.model as m
    code=inspect.getsource(m)
    assert 'twm_v40.train' not in code
    assert 'from twm_v39.data import' not in code
    assert 'TABLE[j]' not in code
    assert 'from twm_v38.model import' not in code


def test_can_request_experiment_before_any_effect_is_seen():
    task=heldout_task(40617,4,(True,False,False),'binary','xor')
    obs=task.observations[:1]  # mode 000; no effect observed at all
    assert collect(obs,task.contexts).templates==()
    proposed=predictor().propose_probe(obs,task.contexts)
    assert proposed in MODES[1:]
    assert proposed != MODES[0]
    unknown=predictor().predict(obs,task.target,task.action,task.contexts)
    assert unknown.status=='insufficient_evidence'
    assert unknown.world.facts==task.target.facts
