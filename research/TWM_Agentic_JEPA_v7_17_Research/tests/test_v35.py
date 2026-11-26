"""v3.5 tests: variable effect cardinality, no oracle leakage, active probes."""
from __future__ import annotations
import inspect
import math
import pytest
import torch
from twm.schema import Atom,Action,World,Rule
from twm_v34.induce import Observation,propose,_candidate_key
from twm_v33.active import Outcome
from twm_v30.model import load as load_transition
from twm_v35.data import generate
from twm_v35.model import SetEvidenceRanker,encode,load,predict_hypotheses
from twm_v35.experiments import CounterfactualExplorer,make_probes,ProbeSpec

@pytest.fixture(scope='module')
def ranker():
    torch.set_num_threads(1)
    return load('checkpoints/twm_v35_set.pt')

@pytest.fixture(scope='module')
def transition():
    return load_transition('checkpoints/twm_v30_rules.pt')


def test_train_data_excludes_hidden_rules():
    ep=generate(901144,effect_count=5,force_arity=4)
    assert all(not o.before.rules and not o.after.rules for o in ep.observations)
    assert len(ep.truth.additions)+len(ep.truth.removals)==5

@pytest.mark.parametrize('n', [1,2,3,4,5])
def test_candidate_generation_variable_effect_count(n):
    ep=generate(900100+n,effect_count=n,force_arity=4)
    batch=encode(ep.observations,max_effects=5,max_pool=6)
    truth=_candidate_key(ep.truth)
    assert truth in {_candidate_key(r) for r in batch.candidates}
    assert batch.effect_mask.size(1)>=n

def test_model_additive_per_effect_scoring(ranker):
    ep=generate(900125,effect_count=5)
    b=encode(ep.observations)
    with torch.no_grad():
        logits=ranker(b)
    assert logits.ndim==1 and logits.shape[0]==len(b.candidates)
    assert torch.isfinite(logits).all()


def test_set_input_independent_of_observation_order(ranker):
    ep=generate(900330,effect_count=3)
    a,_=predict_hypotheses(ep.observations,ranker,top_k=1)
    b,_=predict_hypotheses(list(reversed(ep.observations)),ranker,top_k=1)
    assert _candidate_key(a[0][1])==_candidate_key(b[0][1])
    assert abs(a[0][0]-b[0][0])<1e-5


def test_rename_objects_leaves_rule_ranking_unchanged(ranker):
    ep=generate(900423,effect_count=3)
    mapping={name:f'OBJ_{i}' for i,name in enumerate(sorted({a for o in ep.observations for a in o.before.entities}))}
    def newatom(a):return Atom(a.pred,tuple(mapping.get(x,x) for x in a.args))
    def newworld(w):return World({mapping[k]:v for k,v in w.entities.items()},
                                 frozenset(newatom(f) for f in w.facts),{})
    changed=[Observation(newworld(o.before),Action(o.action.name,tuple(mapping[x] for x in o.action.args)),
                         newworld(o.after),o.attempted,o.succeeded) for o in ep.observations]
    a,_=predict_hypotheses(ep.observations,ranker,top_k=1)
    b,_=predict_hypotheses(changed,ranker,top_k=1)
    assert _candidate_key(a[0][1])==_candidate_key(b[0][1])


def test_checkpoint_never_requires_true_rule(ranker):
    ep=generate(900554,effect_count=4)
    obs=ep.observations
    assert all(not x.before.rules for x in obs)
    ranked,n=predict_hypotheses(obs,ranker)
    assert n>=5 and ranked


def test_true_rule_not_in_inference_code():
    import twm_v35.model as model
    import twm_v35.experiments as experiments
    for module in (model,experiments):
        src=inspect.getsource(module)
        assert 'from twm.oracle' not in src and 'import twm.oracle' not in src


def test_effect_count_generalization_check(ranker):
    ep=generate(975311+5*100003,effect_count=5,force_arity=4)
    ranked,_=predict_hypotheses(ep.observations,ranker,top_k=1)
    assert _candidate_key(ranked[0][1])==_candidate_key(ep.truth)


def test_probe_generation_uses_visible_facts_only(ranker):
    ep=generate(358802,effect_count=1,force_arity=2,correlated_noise=True)
    ranked,_=predict_hypotheses(ep.observations,ranker,top_k=5)
    candidates=[r for _,r in ranked]
    probes=make_probes(ep.observations,candidates)
    assert probes and all(not p.initial.rules for p in probes)
    assert all(p.cost>0 for p in probes)
    assert len({p.name for p in probes})==len(probes)


def test_active_probe_information_never_negative(ranker,transition):
    ep=generate(358802,effect_count=1,force_arity=2,correlated_noise=True)
    ranked,_=predict_hypotheses(ep.observations,ranker,top_k=5)
    rules=[r for _,r in ranked]
    learner=CounterfactualExplorer(transition,rules,make_probes(ep.observations,rules))
    chosen=learner.suggest()
    assert chosen.status=='informative'
    assert chosen.probe is not None
    assert 0<chosen.information_bits<=math.log2(len(rules))+1e-6


def test_external_outcome_changes_belief(ranker,transition):
    from twm.oracle import step # TEST HARNESS ONLY
    ep=generate(358802,effect_count=1,force_arity=2,correlated_noise=True)
    ranked,_=predict_hypotheses(ep.observations,ranker,top_k=5)
    rules=[r for _,r in ranked]
    learner=CounterfactualExplorer(transition,rules,make_probes(ep.observations,rules))
    prob=learner.suggest().probe
    w=World(prob.initial.entities,prob.initial.facts,{ep.truth.action:ep.truth})
    final,ok=step(w,prob.action)
    assert learner.observe(prob,Outcome(ok,final.facts))=='updated'
    assert max(learner.belief)>1/len(rules)


def test_planner_does_not_invent_outcome_on_mismatch(ranker,transition):
    ep=generate(358802,effect_count=1,force_arity=2,correlated_noise=True)
    ranked,_=predict_hypotheses(ep.observations,ranker,top_k=5)
    rules=[r for _,r in ranked]
    learner=CounterfactualExplorer(transition,rules,make_probes(ep.observations,rules))
    p=learner.suggest().probe
    before=list(learner.belief)
    false_fact=Atom('impossible_observed_effect',p.action.args[:1])
    status=learner.observe(p,Outcome(True,frozenset({false_fact})))
    assert status=='model_mismatch'
    assert learner.belief==before


def test_probe_validation_rejects_outside_menu(ranker,transition):
    ep=generate(358802,effect_count=1,force_arity=2,correlated_noise=True)
    ranked,_=predict_hypotheses(ep.observations,ranker,top_k=5)
    rules=[r for _,r in ranked]
    probes=make_probes(ep.observations,rules)
    learner=CounterfactualExplorer(transition,rules,probes)
    with pytest.raises(ValueError,match='Unknown probe'):
        learner.observe(ProbeSpec('not_in_menu',probes[0].initial,probes[0].action),
                        Outcome(True,frozenset()))


def test_no_probes_if_no_observations():
    assert make_probes([],[])==[]
