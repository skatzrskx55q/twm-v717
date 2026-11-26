"""v6.4 DAgger-style collection, independent inference and strict regression."""
import ast
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from twm_v61.world import NumericWorld,NumericAction,NumericLaw
from twm_v63.world import JointLaw
from twm_v63.evaluate import load,exact_world
from twm_v63.inference import predict
from twm_v64 import onpolicy


def scene():
    w=NumericWorld((7,3,1,0),(12,12,12,12),frozenset({(0,1)}),
                    frozenset({(1,2)}),frozenset({(0,2)}))
    a=NumericAction(0,1,2,1,'transfer')
    l=JointLaw(NumericLaw(True,True,True),'move_owner')
    return w,a,l


def test_neural_runtime_never_imports_training_or_reference_oracle():
    for rel in ('twm_v63/model.py','twm_v63/inference.py','twm_v64/__init__.py'):
        tree=ast.parse(Path(rel).read_text())
        module_imports=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom):module_imports.append(node.module or '')
            if isinstance(node,ast.Import):module_imports.extend(x.name for x in node.names)
        assert not any('teacher' in name or 'reference' in name or 'twm_v64.onpolicy' in name
                       for name in module_imports)


def test_collector_queries_expert_on_own_next_state_not_oracle_next(monkeypatch):
    w,a,l=scene()
    monkeypatch.setattr(onpolicy,'sample',lambda *args,**kwargs:(w,a,l.numeric))
    monkeypatch.setattr(onpolicy,'action_and_law',lambda rng,n:(a,l))
    injected=replace(w,nearby=frozenset({(0,2),(3,1)}))
    monkeypatch.setattr(onpolicy,'predict',lambda model,state,action,law:injected)
    cases,stats=onpolicy.collect(object(),seed=1,target=2,horizon=2)
    assert cases[0][0]==w
    assert cases[1][0]==injected
    assert cases[0][3]!=injected
    assert stats['model_vs_teacher_errors']==2
    assert stats['invalid_episodes']==0


def test_collector_does_not_repair_invalid_predicted_state(monkeypatch):
    w,a,l=scene()
    monkeypatch.setattr(onpolicy,'sample',lambda *args,**kwargs:(w,a,l.numeric))
    monkeypatch.setattr(onpolicy,'action_and_law',lambda rng,n:(a,l))
    impossible=replace(w,stocks=(100,3,1,0))
    monkeypatch.setattr(onpolicy,'predict',lambda *args:impossible)
    cases,stats=onpolicy.collect(object(),seed=3,target=3,horizon=5)
    assert len(cases)==3
    assert all(c[0]==w for c in cases)
    assert stats['invalid_episodes']==3
    assert stats['episodes']==3


def test_onpolicy_checkpoint_runs_joint_numeric_and_relational_prediction():
    torch.set_num_threads(1)
    w,a,l=scene()
    model=load('checkpoints_v64/joint_onpolicy_seed641.pt')
    new=predict(model,w,a,l)
    assert len(new.stocks)==len(w.stocks)
    assert hasattr(new,'owns') and hasattr(new,'nearby')
    assert len(model.edge_logits(
        torch.from_numpy(__import__('twm_v61.world',fromlist=['read_features']).read_features(w,a,l.numeric)),
        torch.tensor([[0,1]]),torch.zeros((1,15))))==1


def test_audit_seeds_do_not_overlap_training_or_development_ranges():
    from twm_v64.audit import run
    import inspect
    src=inspect.getsource(run)
    assert '770001' in src and '790001' in src
    from twm_v64.train import train
    training=inspect.getsource(train)
    assert '710000' in training and '740000' in training
