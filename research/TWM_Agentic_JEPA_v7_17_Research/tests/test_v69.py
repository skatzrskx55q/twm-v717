"""Tests for v6.9 sequence training; no oracle in deployed inference."""
import ast
from pathlib import Path
import torch
from twm_v69.train import (make_episodes, load, rolled_step,
                           dense_relations, loss_episode, dev_score)
from twm_v69.audit import MODELS
from twm_v63.inference import predict
from twm_v63.evaluate import exact_world


def _base():
    torch.set_num_threads(1)
    return load('checkpoints_v65/joint_mixed_seed654.pt')


def test_training_episodes_are_consistent_oracle_trajectories():
    from twm_v63.teacher import reference_next
    for initial, turns in make_episodes(440001,3,4):
        state=initial
        for before,action,law,next_world,event in turns:
            assert state==before
            truth,accepted=reference_next(before,action,law)
            assert next_world==truth
            assert event==accepted
            state=next_world


def test_runtime_inference_does_not_import_teacher():
    for name in ('twm_v63/inference.py','twm_v63/model.py','twm_v69/audit.py'):
        if name.endswith('audit.py'): continue  # evaluator legitimately imports reference labels
        tree=ast.parse(Path(name).read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom):
                assert 'teacher' not in (node.module or '')
            elif isinstance(node,ast.Import):
                assert not any('teacher' in alias.name for alias in node.names)


def test_temporal_gradient_reaches_first_edge_decisions():
    model=_base()
    initial,turns=make_episodes(310123,1,2)[0]
    stock=torch.tensor(initial.stocks,dtype=torch.float32)
    rel=dense_relations(initial)
    _,action1,law1,_,_=turns[0]
    s1,r1,details1=rolled_step(model,stock,rel,initial.capacities,initial,action1,law1)
    details1[-1].retain_grad()
    before2,action2,law2,_,_=turns[1]
    s2,r2,_=rolled_step(model,s1,r1,initial.capacities,before2,action2,law2)
    (s2.sum()+r2.sum()).backward()
    assert details1[-1].grad is not None
    assert float(details1[-1].grad.abs().sum())>1e-7


def test_teacher_forced_and_rollout_losses_both_differentiable():
    model=_base()
    ep=make_episodes(340001,1,3)[0]
    loss_a,_=loss_episode(model,ep,True)
    loss_b,_=loss_episode(model,ep,False)
    assert torch.isfinite(loss_a) and torch.isfinite(loss_b)
    assert float(loss_a.detach())>=0 and float(loss_b.detach())>=0
    # The hard-forward states can coincide exactly on an easy episode.
    # BPTT still has a *different gradient* through earlier actions.
    model.zero_grad(set_to_none=True)
    loss_a.backward()
    grad_a=model.edge_head[-1].weight.grad.detach().clone()
    model.zero_grad(set_to_none=True)
    loss_b.backward()
    grad_b=model.edge_head[-1].weight.grad.detach().clone()
    assert (grad_a-grad_b).abs().sum().item()>1e-6


def test_all_saved_checkpoints_load_and_retain_schema():
    initial,turns=make_episodes(420001,1,3)[0]
    _,action,law,_,_=turns[0]
    for name,path in MODELS.items():
        m=load(path)
        state=predict(m,initial,action,law)
        assert len(state.stocks)==len(initial.stocks)
        assert state.capacities==initial.capacities
        assert set(state.__dataclass_fields__)==set(initial.__dataclass_fields__)


def test_reserved_development_seeds_do_not_overlap_audit():
    import json
    from pathlib import Path
    for name in ('bptt_seed691.json','teacher_forced_seed691.json',
                 'bptt_seed692.json','teacher_forced_seed692.json'):
        record=json.loads((Path('checkpoints_v69')/name).read_text())
        assert record['training_seed']<3000000
        assert record['development_seed']<3000000
        assert record['reserved_audit_seed_min']>=3100000


def test_audit_same_examples_across_parent_and_arms():
    import json
    d=json.loads(Path('results_v69/heldout_audit.json').read_text())
    assert len(d['results'])==6
    for key,item in d['results'].items():
        assert item['ordinary']['total']==150
        assert item['unseen_amount6']['total']==75
        assert item['counterfactual_four']['total_variants']==120
        assert item['rollout_45']['count']==8
        assert item['rollout_90']['count']==5
        assert item['short_5step_episodes']['episodes']==30
