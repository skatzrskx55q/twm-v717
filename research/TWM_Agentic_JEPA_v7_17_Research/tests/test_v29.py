"""v2.9 conservative OOD calibration and invariant checks."""
import ast,inspect,random,torch,pytest
from twm.schema import World,Action,Atom
from twm_v29.ood_data import make_structural_trial
from twm_v29.predictor import load,GroundingConfidence
from twm_v29.train import sample_features
from twm_v28.model import load as load_old

@pytest.fixture(scope='module')
def predictor():
    torch.set_num_threads(1)
    return load()

@pytest.mark.parametrize('family',['binary','ternary','quaternary','fork'])
def test_positive_structures(predictor,family):
    for i,hops in enumerate((2,4,7,9)):
        trial=make_structural_trial(random.Random(501+i),grammar=family,hops=hops,
                                   seed_label='heldout_positive')
        state,valid,d=predictor.predict_audited(trial.observations,trial.target,trial.target_action)
        assert valid is True and d['status']=='complete'
        assert state.facts==trial.truth.facts

@pytest.mark.parametrize('family',['bridge_broken','predicate_swap','role_scrambled'])
def test_unjustified_grounding_is_abstained(predictor,family):
    for i,hops in enumerate((2,4,7,9)):
        trial=make_structural_trial(random.Random(605+i),grammar=family,hops=hops)
        state,valid,d=predictor.predict_audited(trial.observations,trial.target,trial.target_action)
        assert d['status']=='partial_ambiguous'
        assert state.facts==trial.target.facts


def test_no_controls_returns_insufficient_evidence(predictor):
    trial=make_structural_trial(random.Random(119),grammar='quaternary')
    observations=tuple(o for o in trial.observations if o.performed)
    w,v,d=predictor.predict_audited(observations,trial.target,trial.target_action)
    assert v is None and d['status']=='insufficient_controls'
    assert w.facts==trial.target.facts


def test_support_gates_are_trainable_not_a_graph_path_oracle():
    p=load()
    assert isinstance(p.binder.confidence,GroundingConfidence)
    assert sum(x.numel() for x in p.binder.confidence.parameters())>0
    import twm_v29.predictor as module
    tree=ast.parse(inspect.getsource(module))
    imports=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
    assert 'twm_v29.ood_data' not in imports
    assert 'twm_v28.baselines' not in imports
    assert 'twm.oracle' not in imports
    assert 'trial.truth' not in inspect.getsource(module)


def test_learning_split_excludes_held_out_grammars():
    text=inspect.getsource(sample_features)
    assert "positive=('binary','ternary')" in text
    assert "negative=('bridge_broken','predicate_swap')" in text


def test_checkpoint_shape_and_finite_output(predictor):
    gate=predictor.binder.confidence
    v=gate(torch.rand(4,8))
    assert v.shape==(4,)
    assert torch.isfinite(v).all()


def test_order_independence_on_quaternary_trial(predictor):
    t=make_structural_trial(random.Random(818),grammar='quaternary',hops=4)
    x,_,dx=predictor.predict_audited(t.observations,t.target,t.target_action)
    y,_,dy=predictor.predict_audited(tuple(reversed(t.observations)),t.target,t.target_action)
    assert dx['status']==dy['status']=='complete'
    assert x.facts==y.facts==t.truth.facts


def test_invalid_action_rejected_without_world_edit(predictor):
    for i in range(6):
        t=make_structural_trial(random.Random(9000+i),grammar='quaternary',
                                hops=(2,4,7)[i%3],invalid=True)
        world,valid,d=predictor.predict_audited(t.observations,t.target,t.target_action)
        assert valid is False and d['status']=='invalid_action'
        assert world.facts==t.target.facts
