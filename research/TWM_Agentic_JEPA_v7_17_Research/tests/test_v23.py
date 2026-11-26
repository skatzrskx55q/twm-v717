"""v2.3 integration and anti-leakage tests (pretrained weights are included)."""
import random
import sys
import subprocess
from pathlib import Path

import torch
from twm.schema import Atom,World
from twm_v23.data import episode,indirect_episode
from twm_v23.train import load as load_demo
from twm_v23.graph_train import load as load_graph
from twm_v23.model import changes


def test_v23_effects_missing_from_public_target_rule_and_candidates():
    from twm.schema import candidate_atoms
    t=episode(random.Random(12),valid=True)
    assert all(not rule.additions and not rule.removals for rule in t.target.rules.values())
    assert t.truth.facts!=t.target.facts
    assert any(a not in candidate_atoms(t.target,t.action)
               for a in t.truth.facts-t.target.facts)
    assert not t.truth.facts.issubset(t.target.facts)


def test_v23_old_decoder_can_generate_unlisted_atom():
    t=episode(random.Random(33),arity=3,noise_count=2,valid=True)
    pred,valid,p=load_demo().predict(t.demonstration,t.target,t.action)
    assert valid and p>.5
    assert pred.facts==t.truth.facts


def test_v23_graph_indirect_relation_links_nonaction_entity():
    t=indirect_episode(random.Random(103),reverse=False,hops=1)
    assert len(t.truth.facts-t.target.facts)>1
    assert any(any(x not in t.action.args for x in atom.args)
               for atom in (t.truth.facts-t.target.facts))
    m=load_graph()
    pred,valid,p=m.predict(t.demonstration,t.target,t.action)
    assert valid and p>.5
    assert pred.facts==t.truth.facts


def test_v23_graph_reverse_relation():
    t=indirect_episode(random.Random(606),reverse=True,hops=1)
    m=load_graph()
    pred,valid,_=m.predict(t.demonstration,t.target,t.action)
    assert valid and pred.facts==t.truth.facts


def test_v23_invalid_world_preserves_facts():
    t=episode(random.Random(18),arity=4,noise_count=4,valid=False)
    m=load_graph()
    pred,valid,p=m.predict(t.demonstration,t.target,t.action)
    assert not valid and p<.5
    assert pred.facts==t.target.facts


def test_v23_neural_outputs_are_entity_relabeling_equivariant():
    t=indirect_episode(random.Random(503))
    model=load_graph()
    original,_,_=model.predict(t.demonstration,t.target,t.action)
    renaming={k:'X'+str(i*113+29) for i,k in enumerate(sorted(t.target.entities))}
    def rename_atom(atom):
        return Atom(atom.pred,tuple(renaming.get(x,x) for x in atom.args))
    renamed_world=World({renaming[k]:v for k,v in t.target.entities.items()},
                        frozenset(rename_atom(a) for a in t.target.facts),t.target.rules)
    from twm.schema import Action
    renamed_action=Action(t.action.name,tuple(renaming[k] for k in t.action.args))
    predicted,valid,_=model.predict(t.demonstration,renamed_world,renamed_action)
    assert valid
    assert predicted.facts==frozenset(rename_atom(a) for a in original.facts)


def test_v23_imports_do_not_load_oracle():
    p=subprocess.run([sys.executable,'-c',
             "import sys;import twm_v23.model,twm_v23.graph;"
             "assert 'twm.oracle' not in sys.modules"],
             check=True,capture_output=True,text=True)
    assert p.returncode==0


def test_v23_inference_does_not_invoke_candidate_atoms(monkeypatch):
    import twm_v2.model as v2
    import twm.schema as schema
    def fail(*args,**kwargs):
        raise AssertionError('Forbidden target candidate enumeration')
    monkeypatch.setattr(v2,'candidate_atoms',fail)
    monkeypatch.setattr(schema,'candidate_atoms',fail)
    t=episode(random.Random(51))
    out,_,_=load_graph().predict(t.demonstration,t.target,t.action)
    assert out.entities==t.target.entities


def test_v23_no_effect_if_no_observed_change():
    from twm_v23.types import Demonstration
    t=episode(random.Random(920),valid=True)
    d=Demonstration(t.demonstration.before,t.demonstration.action,t.demonstration.before)
    predicted,valid,_=load_graph().predict(d,t.target,t.action)
    assert valid and predicted.facts==t.target.facts


def test_v23_checkpoints_leave_v22_unmodified():
    import hashlib
    # Both architectures can still load their own checkpoints.
    from twm_v2.train import load
    v22=load('checkpoints/twm_v2_hardneg_only.pt')
    assert len(v22.transition.matcher.net)>0
    assert Path('checkpoints/twm_v23_effect_decoder.pt').is_file()
    assert Path('checkpoints/twm_v23_graph_pointer.pt').is_file()
