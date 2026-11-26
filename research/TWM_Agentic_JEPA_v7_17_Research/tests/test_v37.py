import math
import pytest
import torch
from twm.schema import Atom,World
from twm_v34.induce import lift
from twm_v37.data import generate
from twm_v37.model import (extract,ContrastMechanismNet,load,select_probe,
                           infer,symbolic_infer,decisions,MECHANISMS,MODES)
from twm_v37.active import ActiveContrastSession


def build(seed=370701):
    w=generate(seed,n_effects=8,arity=4)
    return w,w.passive()


def test_passive_experiments_are_confounded():
    w,obs=build()
    ev=extract(obs,w.context_predicate)
    assert len(ev.templates)==8
    assert all(counts[1][1]==counts[2][1]==0 for counts in ev.counts)
    assert all(counts[0][0]==0 and counts[3][0]==2 for counts in ev.counts)


def test_differentiating_cross_trials():
    w,obs=build()
    obs.extend((w.trial(True,False,3000),w.trial(False,True,3001)))
    ev,p=symbolic_infer(obs,w.context_predicate)
    d=decisions(ev,p,.65)
    actual={ (sign,lift(atom,w.action)):MECHANISMS[law] for (sign,atom),law in zip(w.templates,w.mechanisms)}
    assert {k:v for k,(v,_) in d.items()}==actual


def test_informative_probes_are_cross_context():
    _,obs=build()
    ev,p=symbolic_infer(obs,generate(370701,8,4).context_predicate)
    mode,scores=select_probe(p)
    assert mode in ((False,True),(True,False))
    assert scores[mode]>scores[(True,True)]


def test_external_measurement_required():
    w,obs=build()
    m=ContrastMechanismNet()
    session=ActiveContrastSession(m,w.context_predicate,obs)
    n=len(session.observations)
    req=session.next_request()
    assert req.requires_external_result and len(session.observations)==n
    session.update(w.trial(req.perform_action,req.context_enabled,3000))
    assert len(session.observations)==n+1
    with pytest.raises(TypeError):session.update('pretend result')


def test_oracle_not_imported_in_inference_files():
    from pathlib import Path
    import twm_v37.model as mm
    import twm_v37.active as aa
    assert 'from twm.oracle import' not in Path(mm.__file__).read_text()
    assert 'from twm_v37.data import' not in Path(mm.__file__).read_text()
    assert 'from twm_v37.data import' not in Path(aa.__file__).read_text()


def test_new_names_and_arity():
    w,obs=build(370802)
    ev=extract(obs,w.context_predicate)
    assert len(ev.templates)==8
    assert all(len(x[1].args)<=4 for x in ev.templates)


def test_wrong_context_marker_changes_experiment_features():
    w,obs=build(370802)
    ev=extract(obs,w.context_predicate)
    ev_bad=extract(obs,'nonexistent-marker')
    assert not torch.equal(ev.features,ev_bad.features)


def test_model_checkpoint_roundtrip(tmp_path):
    from twm_v37.model import save
    net=ContrastMechanismNet(width=24)
    target=tmp_path/'model.pt'
    save(net,target)
    restored=load(target)
    x=torch.rand(3,12)
    assert torch.equal(net(x),restored(x))


def test_invalid_action_signature_in_single_session():
    from twm_v34.induce import Observation
    from twm.schema import Action
    w,obs=build()
    s=ActiveContrastSession(ContrastMechanismNet(),w.context_predicate,obs)
    o=obs[0]
    with pytest.raises(ValueError):
        s.update(Observation(o.before,Action('wrong',o.action.args),o.after,o.attempted,o.succeeded))


def test_two_cross_trials_identify_all_modes():
    for seed in (370701,370702,370703):
        w,obs=build(seed)
        obs.extend([w.trial(True,False,1),w.trial(False,True,2)])
        ev,p=symbolic_infer(obs,w.context_predicate)
        assert all(max(row)>.96 for row in p)


def test_no_identifying_experiment_available_abstains():
    w,obs=build(370701)
    session=ActiveContrastSession(ContrastMechanismNet(),w.context_predicate,obs,
        available_modes=((False,False),(True,True)))
    assert session.next_request() is None


def test_no_hidden_world_mutation_in_session():
    w,obs=build(370711)
    before=tuple(obs)
    session=ActiveContrastSession(ContrastMechanismNet(),w.context_predicate,obs)
    for _ in range(2):
        assert session.next_request().requires_external_result
    assert tuple(session.observations)==before


def test_passive_identifiability_is_impossible_for_catalog():
    w,obs=build(370718)
    _,posterior=symbolic_infer(obs,w.context_predicate)
    assert all(all(abs(p-.25)<1e-9 for p in row) for row in posterior)


def test_saved_neural_model_recovers_new_arity_with_two_interventions():
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'checkpoints/twm_v37_contrast.pt'
    assert path.exists()
    net=load(path)
    for seed in (370905,370906,370907):
        w,obs=build(seed)
        obs.extend([w.trial(False,True,3000),w.trial(True,False,3001)])
        ev,posterior=infer(obs,w.context_predicate,net)
        pred=decisions(ev,posterior)
        actual={ (direction,lift(atom,w.action)):MECHANISMS[law]
                 for (direction,atom),law in zip(w.templates,w.mechanisms)}
        assert {k:v for k,(v,_) in pred.items()}==actual
