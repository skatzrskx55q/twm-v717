"""v2.8 regression tests; all truth read in tests only."""
import random,inspect,ast
import pytest
from twm.schema import Atom,Action,World,Rule
from twm_v27.model import Observation
from twm_v28.data import make_remote_trial
from twm_v28.model import load,V28Predictor,NeuralGraphBinder,observed_edits
from twm_v28.baselines import SymbolicPathBinder,SymbolicMatchedDifference

@pytest.fixture(scope='module')
def engine():
    return load(validity=True,selector_variant='v28')


def test_graph_remote_effects_not_enumerated_in_rule(engine):
    t=make_remote_trial(random.Random(28),split='new',hops=7,distractors=3)
    assert not t.target.rules[t.target_action.name].additions
    assert not t.target.rules[t.target_action.name].removals
    w,valid,diag=engine.predict_audited(t.observations,t.target,t.target_action)
    assert valid and diag['status']=='complete'
    assert w.facts==t.truth.facts
    assert w.facts!=t.target.facts


def test_multi_obs_filter_noise_not_all_deltas(engine):
    t=make_remote_trial(random.Random(928),split='noise',hops=4,noise=5)
    w,_,diag=engine.predict_audited(t.observations,t.target,t.target_action)
    assert w.facts==t.truth.facts
    assert diag['candidate_count']>diag['applied']


def test_invalid_action_freezes_world(engine):
    t=make_remote_trial(random.Random(139),split='invalid',hops=5,invalid=True)
    w,v,d=engine.predict_audited(t.observations,t.target,t.target_action)
    assert v is False and d['status']=='invalid_action'
    assert w.facts==t.target.facts==t.truth.facts


def test_no_controls_abstain(engine):
    t=make_remote_trial(random.Random(230),split='no_controls',hops=3)
    acted=tuple(x for x in t.observations if x.performed)
    w,v,d=engine.predict_audited(acted,t.target,t.target_action)
    assert v is None and d['status']=='insufficient_controls'
    assert w.facts==t.target.facts


def test_observation_order_equivariance(engine):
    t=make_remote_trial(random.Random(412),split='shuffle',hops=6)
    w1,v1,d1=engine.predict_audited(t.observations,t.target,t.target_action)
    w2,v2,d2=engine.predict_audited(tuple(reversed(t.observations)),t.target,t.target_action)
    assert w1.facts==w2.facts==t.truth.facts and v1==v2


def rename_world(w,m):
    return World({m.get(x,x):t for x,t in w.entities.items()},
                 frozenset(Atom(a.pred,tuple(m.get(x,x) for x in a.args)) for a in w.facts),
                 dict(w.rules))


def test_target_identifier_relabel_equivariance(engine):
    t=make_remote_trial(random.Random(219),split='rename',hops=8)
    mapper={name:f'renamed_{i*37:04d}' for i,name in enumerate(reversed(sorted(t.target.entities)))}
    renamed=rename_world(t.target,mapper)
    act=Action(t.target_action.name,tuple(mapper[x] for x in t.target_action.args))
    w,v,d=engine.predict_audited(t.observations,renamed,act)
    expected=rename_world(t.truth,mapper)
    assert v and w.facts==expected.facts


def test_symbolic_baseline_competitive():
    model=load(selector_variant='v28')
    baseline=SymbolicMatchedDifference(V28Predictor(SymbolicPathBinder(),model.selector))
    for seed in [701,702,703]:
        t=make_remote_trial(random.Random(seed),split='base',hops=7)
        w,v,d=baseline.predict_audited(t.observations,t.target,t.target_action)
        assert w.facts==t.truth.facts


def test_candidate_edit_is_only_public_observed_change():
    t=make_remote_trial(random.Random(611),split='changed',hops=2)
    for o in t.observations:
        d=observed_edits(o)
        assert {e.atom for e in d if e.operation=='add'}==o.after.facts-o.before.facts
        assert {e.atom for e in d if e.operation=='remove'}==o.before.facts-o.after.facts


def test_inference_does_not_import_truth_generator():
    import twm_v28.model as model
    source=inspect.getsource(model)
    root=ast.parse(source)
    imports=[n.module for n in ast.walk(root) if isinstance(n,ast.ImportFrom)]
    assert 'twm_v28.data' not in imports and 'twm.oracle' not in imports
    assert 'task.truth' not in source


def test_unpaired_metadata_is_not_identical_to_absent_controls(engine):
    t=make_remote_trial(random.Random(177),split='unpaired',hops=4,difficulty='unpaired')
    assert all(o.group_id is None for o in t.observations)
    w,v,d=engine.predict_audited(t.observations,t.target,t.target_action)
    assert v and w.facts==t.truth.facts


def test_binder_per_request_cache_invalidated(engine):
    t=make_remote_trial(random.Random(322),split='cache',hops=3)
    engine.predict_audited(t.observations,t.target,t.target_action)
    first_calls=engine.binder.calls
    engine.predict_audited(t.observations,t.target,t.target_action)
    assert engine.binder.calls>first_calls  # never reuse previous-world embeddings


def test_indistinguishable_remote_entities_produce_abstention():
    """Clone the target's correct path to make two equally grounded endpoints."""
    from collections import deque
    t=make_remote_trial(random.Random(7007),hops=4,effect_count=1,distractors=0)
    src=t.target; effect=next(iter(t.truth.facts-t.target.facts));endpoint=effect.args[0]
    root=t.target_action.args[0]
    q=deque([(root,(),(root,))]);path=None
    while q:
        current,edges,nodes=q.popleft()
        if current==endpoint:path=(edges,nodes);break
        for atom in src.facts:
            if len(atom.args)!=2 or current not in atom.args or '_edge' not in atom.pred:
                continue
            nxt=atom.args[1] if atom.args[0]==current else atom.args[0]
            if nxt not in nodes:q.append((nxt,edges+(atom,),nodes+(nxt,)))
    assert path is not None
    edges,nodes=path
    renames={x:f'cloned_{i}' for i,x in enumerate(nodes[1:])}
    cloned={Atom(e.pred,tuple(renames.get(x,x) for x in e.args)) for e in edges}
    w=src.copy();w.entities.update({v:src.entities[k] for k,v in renames.items()})
    w=w.with_facts(src.facts|cloned)
    predictor=load(selector_variant='v28')
    predicted,valid,audit=predictor.predict_audited(t.observations,w,t.target_action)
    assert valid is True and audit['status']=='partial_ambiguous'
    assert predicted.facts==w.facts


def test_two_actions_use_predicted_persistent_world():
    from twm_v27.rollout import MultiObsRollout,EvidenceRequest
    first=make_remote_trial(random.Random(802),split='actA',hops=4)
    second=make_remote_trial(random.Random(804),split='actB',hops=6)
    union=World({**first.target.entities,**second.target.entities},
         frozenset(first.target.facts|second.target.facts),
         {**first.target.rules,**second.target.rules})
    expected=first.truth.facts|second.truth.facts
    model=load(validity=True,selector_variant='v28')
    trace=MultiObsRollout(model).run(union,(
         EvidenceRequest(first.observations,first.target_action),
         EvidenceRequest(second.observations,second.target_action)))
    assert trace.status=='complete' and len(trace.steps)==2
    assert trace.final.facts==expected
    assert trace.steps[0].state.facts!=trace.final.facts
