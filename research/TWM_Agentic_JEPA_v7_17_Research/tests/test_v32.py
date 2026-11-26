"""Regression, source arbitation, epistemic honesty, invariance tests v3.2."""
from pathlib import Path
import ast,random,inspect
import pytest
import torch
from twm.schema import World,Atom,Rule,Action
from twm_v27.model import Observation
from twm_v32.model import load,LearnedTransition
from twm_v32.data import make_trial
from twm_v32.gate import MERGE,RULE_ONLY,ABSTAIN,load as load_gate,evidence_features

@pytest.fixture(scope='module')
def engine():
    torch.set_num_threads(1)
    return load()

@pytest.mark.parametrize('depth',[2,5,9])
def test_matched_remote_and_rule_effect_exact(engine,depth):
    for seed in (32001+depth,32771+depth):
        t=make_trial(random.Random(seed),'matched',depth)
        p=engine.predict(t.world,t.action,t.observations)
        assert p.status=='complete' and p.valid is True
        assert p.state.facts==t.truth.facts

@pytest.mark.parametrize('kind',['foreign','without_tag','mixed_sources','no_control'])
def test_insufficient_context_never_commits(engine,kind):
    t=make_trial(random.Random(32004),kind,4)
    p=engine.predict(t.world,t.action,t.observations)
    assert p.status=='insufficient_evidence'
    assert p.state.facts==t.world.facts
    assert p.audit['gate_decision']=='abstain'


def test_stable_intervention_uses_rule_only_provisionally(engine):
    t=make_trial(random.Random(32011),'stable',3)
    r=engine.predict(t.world,t.action,t.observations)
    assert r.status=='rule_only_provisional' and r.state.facts==t.truth.facts


def test_no_evidence_abstains(engine):
    t=make_trial(random.Random(32012),'matched',4)
    r=engine.predict(t.world,t.action,())
    assert r.status=='insufficient_evidence' and r.state.facts==t.world.facts


def test_no_applicable_rule_not_inferred_from_positive_demonstrations(engine):
    t=make_trial(random.Random(32013),'matched',4)
    w=World(dict(t.world.entities),t.world.facts,{})
    r=engine.predict(w,t.action,t.observations)
    assert r.status=='unknown_action' and r.valid is None
    assert r.state.facts==w.facts


def test_invalid_rule_cannot_be_overridden_by_observations(engine):
    t=make_trial(random.Random(32014),'matched',4)
    old=t.world.rules[t.action.name]
    bad=Rule(old.action,old.params,(Atom('unseen_requirement',(old.params[0],)),),old.additions,old.removals)
    w=World(dict(t.world.entities),t.world.facts,{**t.world.rules,t.action.name:bad})
    r=engine.predict(w,t.action,t.observations)
    assert r.status=='invalid_action' and r.valid is False
    assert r.state.facts==w.facts


def test_explicit_effect_counterfactual_changes_only_declared_side(engine):
    t=make_trial(random.Random(32015),'matched',4)
    old=t.world.rules[t.action.name]
    replacement=Atom('new_rule_effect',(old.params[0],))
    changed=Rule(old.action,old.params,old.conditions,(replacement,),old.removals)
    w=World(dict(t.world.entities),t.world.facts,{**t.world.rules,t.action.name:changed})
    p=engine.predict(t.world,t.action,t.observations)
    q=engine.predict(w,t.action,t.observations)
    assert p.status==q.status=='complete'
    assert Atom('new_rule_effect',(t.action.args[0],)) in q.state.facts
    assert p.state.facts!=q.state.facts


def test_renaming_entities_is_equivariant(engine):
    t=make_trial(random.Random(32016),'matched',3)
    objects={name:'renamed_instance_'+str(i) for i,name in enumerate(sorted(t.world.entities))}
    # Source and target may have DISJOINT ids. Preserve a uniform mapping over all
    # participants in the current visible evidence universe.
    for o in t.observations:
        for w in (o.before,o.after):
            for name in w.entities:
                if name not in objects:objects[name]='renamed_instance_'+str(len(objects))
    def rw(w):
        return World({objects[k]:v for k,v in w.entities.items()},
                     frozenset(Atom(a.pred,tuple(objects[v] for v in a.args)) for a in w.facts),dict(w.rules))
    act=lambda a:Action(a.name,tuple(objects[v] for v in a.args))
    obs=tuple(Observation(rw(o.before),rw(o.after),act(o.action),o.performed,o.group_id) for o in t.observations)
    r=engine.predict(t.world,t.action,t.observations)
    rr=engine.predict(rw(t.world),act(t.action),obs)
    assert r.status==rr.status
    assert rr.state.facts==rw(r.state).facts


def test_gate_checkpoint_runs_cpu():
    gate=load_gate()
    assert all(p.device.type=='cpu' for p in gate.parameters())


def test_nonidentifiable_pair_returns_same_output_for_same_inputs(engine):
    t=make_trial(random.Random(32021),'matched',4)
    first=engine.predict(t.world,t.action,t.observations)
    second=engine.predict(t.world,t.action,t.observations)
    assert first.state.facts==second.state.facts
    from twm_v30.model import predict as rule_predict
    assert t.truth.facts!=rule_predict(engine.previous.rule_model,t.world,t.action).state.facts
    # A different hidden law can make rule-only outcome correct, but no input
    # changed; this test documents the identification impossibility.


def test_evaluation_truth_not_imported_during_inference():
    for mod in ('twm_v32.model','twm_v32.gate'):
        m=__import__(mod,fromlist=[''])
        tree=ast.parse(inspect.getsource(m))
        imports=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
        assert not any(x and (x.endswith('.data') or x.endswith('.oracle') or x.endswith('.benchmark') or x in ('twm_v32.data','twm.oracle','twm_v32.benchmark')) for x in imports)
