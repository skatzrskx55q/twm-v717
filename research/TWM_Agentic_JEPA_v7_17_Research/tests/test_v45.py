"""Strict non-oracle tests for episodic v4.5 research branch."""
import inspect
import tempfile
from pathlib import Path
import numpy as np
import torch
from twm_v45.meta import ParityMetaLearner,EvidenceEpisode,parity_features,validate
from twm_v45.data import make_episode
from twm_v45.benchmark import symbolic_parity


def sample():
    rng=np.random.default_rng(11)
    x,y,q,t,_,_=make_episode(rng,n=6,k=3,support=25,holdout=4)
    return x,y,q,t


def test_shapes_and_probability():
    x,y,q,_=sample()
    net=ParityMetaLearner()
    probs,weight,corr=net.predict(*map(torch.from_numpy,(x,y,q)))
    assert probs.shape==(4,)
    assert weight.shape==(128,)
    assert np.isclose(float(weight.sum().detach()),1)
    assert ((probs.detach().numpy()>=0)&(probs.detach().numpy()<=1)).all()


def test_candidate_represents_five_factor_parity_without_order_cap():
    n=7
    q=torch.tensor([[-1,-1,-1,-1,-1,1,1],[1,1,1,1,1,1,1]],dtype=torch.float32)
    basis=parity_features(q,torch.tensor([31],dtype=torch.long))
    assert basis.shape==(2,1)
    assert float(basis[0,0])==-1
    assert float(basis[1,0])==1


def test_factor_permutation_equivariance():
    x,y,q,_=sample();net=ParityMetaLearner()
    inds=[2,0,4,3,5,1]
    with torch.no_grad():
        a=net.predict(*map(torch.from_numpy,(x,y,q)))[0].numpy()
        b=net.predict(*map(torch.from_numpy,(x[:,inds],y,q[:,inds])))[0].numpy()
    np.testing.assert_allclose(a,b,atol=1e-6)


def test_support_order_invariance():
    x,y,q,_=sample();net=ParityMetaLearner();ix=np.arange(len(x))[::-1]
    with torch.no_grad():
        a=net.predict(*map(torch.from_numpy,(x,y,q)))[0].numpy()
        b=net.predict(*map(torch.from_numpy,(x[ix].copy(),y[ix].copy(),q)))[0].numpy()
    np.testing.assert_allclose(a,b,atol=1e-6)


def test_query_is_not_measured_or_world_mutation():
    x,y,q,_=sample(); net=ParityMetaLearner()
    p=net.propose(EvidenceEpisode(x,y),q[0])
    assert p.may_update_world is False
    assert p.status in {'insufficient_evidence','provisional_hypothesis','possible_out_of_family_law'}
    assert p.measured_count==25


def test_unknown_family_no_claim_of_correctness():
    net=ParityMetaLearner()
    assert 'unknown' not in net.propose(EvidenceEpisode(*sample()[:2]),sample()[2][0]).status
    # The API does not return a factual state transition or pretend certainty.
    assert not hasattr(net,'step_world')


def test_invalid_input_caught():
    x,y,q,_=sample()
    for badx,bady in ((x,y[:-1]),(x*0,y),(x[:2],y[:2])):
        try:validate(badx,bady)
        except ValueError:pass
        else:raise AssertionError('accepted invalid evidence')


def test_serialization_reproduces_outputs():
    x,y,q,_=sample();net=ParityMetaLearner()
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'neural.pt';net.save(p)
        restored=ParityMetaLearner.load(p)
        with torch.no_grad():
            a=net.predict(*map(torch.from_numpy,(x,y,q)))[0].numpy()
            b=restored.predict(*map(torch.from_numpy,(x,y,q)))[0].numpy()
        np.testing.assert_array_equal(a,b)


def test_runtime_no_oracle_import():
    import twm_v45.meta as m
    source=inspect.getsource(m)
    assert 'from .data import' not in source
    assert 'twm.oracle' not in source
    assert 'true_law' not in source


def test_symbolic_baseline_is_strong():
    x,y,q,t=sample()
    p,fit=symbolic_parity(x,y,q)
    assert fit>=.95
    assert int(((p>=.5)==(t>0)).sum())==len(q)


def test_global_parameters_can_update_with_gradient():
    x,y,q,t=sample()
    net=ParityMetaLearner(hidden=16)
    w=net.scorer[0].weight.clone()
    pred,_,_=net.predict(*map(torch.from_numpy,(x,y,q)))
    loss=torch.nn.functional.binary_cross_entropy(pred,(torch.from_numpy(t)+1)/2)
    optimizer=torch.optim.SGD(net.parameters(),lr=.3)
    optimizer.zero_grad(); loss.backward();optimizer.step()
    assert not torch.equal(w,net.scorer[0].weight)


def test_typed_graph_facts_and_entity_renaming_invariant():
    from twm_v45.relational import Atom,RecordedObservation,RelationalFactorView
    atoms=(Atom('powered_by',('machine','battery')),
           Atom('interlock',('robot','arm','switch','door')),
           Atom('connected',('machine','door')))
    view=RelationalFactorView(atoms)
    facts=[frozenset([atoms[i] for i in range(3) if ((j>>i)&1)]) for j in range(8)]
    obs=[RecordedObservation(facts[i],1 if i in (1,3,5,7) else -1) for i in range(5)]
    evidence=view.evidence(obs)
    mapping={'machine':'m9','battery':'b2','arm':'arm7','switch':'sw','door':'d4','robot':'r1'}
    relabel=view.renamed(mapping)
    new_obs=[RecordedObservation(frozenset(a.renamed(mapping) for a in o.facts),
                                 o.measured_outcome) for o in obs]
    renamed_evidence=relabel.evidence(new_obs)
    np.testing.assert_array_equal(evidence.states,renamed_evidence.states)
    np.testing.assert_array_equal(evidence.measured_outputs,renamed_evidence.measured_outputs)
    np.testing.assert_array_equal(view.encode_state(facts[-1]),
              relabel.encode_state(frozenset(a.renamed(mapping) for a in facts[-1])))
    net=ParityMetaLearner()
    with torch.no_grad():
        a=net.predict(torch.from_numpy(evidence.states),torch.from_numpy(evidence.measured_outputs),
                      torch.from_numpy(view.encode_state(facts[-1])[None,:]))[0]
        b=net.predict(torch.from_numpy(renamed_evidence.states),torch.from_numpy(renamed_evidence.measured_outputs),
                      torch.from_numpy(relabel.encode_state(frozenset(a.renamed(mapping) for a in facts[-1]))[None,:]))[0]
    torch.testing.assert_close(a,b)


def test_active_researcher_observation_must_be_external():
    from twm_v45.researcher import Researcher
    x,y,q,_=sample()
    r=Researcher(ParityMetaLearner(),EvidenceEpisode(x,y))
    p=r.suggest_experiment()
    assert p['status']=='external_measurement_required'
    assert p['may_update_world'] is False
    try:r.suggest_experiment()
    except RuntimeError:pass
    else:raise AssertionError('second experiment was not blocked')
    try:r.observe_external(p['requested_conditions'],0)
    except ValueError:pass
    else:raise AssertionError('fabricated zero measurement accepted')
    ans=r.observe_external(p['requested_conditions'],+1)
    assert ans['measured_count']==len(y)+1
    assert ans['world_state_changed'] is False
    assert r.provisional(q[0]).may_update_world is False


def test_runtime_researcher_has_no_offline_generator():
    import inspect,twm_v45.researcher as r
    txt=inspect.getsource(r)
    assert 'from .data import' not in txt and 'true_law' not in txt
