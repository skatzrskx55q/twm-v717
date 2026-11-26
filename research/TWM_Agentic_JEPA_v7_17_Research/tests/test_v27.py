import random
import torch
import pytest
from twm.schema import Atom,Action,World
from twm_v27.model import (Observation,Pattern,parse_changes,candidate_table,
                            pattern_features,CausalEffectSelector,apply_selection,
                            V27Transition)
from twm_v27.data import make_trial
from twm_v27.baselines import intersection_minus_controls


def test_opaque_names_direct_role_delta_and_no_implicit_truth():
    task=make_trial(random.Random(34),split='random',acted=4,controls=3)
    patterns,sets=candidate_table(task.observations)
    assert patterns
    assert pattern_features(task.observations,patterns,sets).shape==(len(patterns),16)
    assert all(isinstance(p,Pattern) for p in patterns)
    import ast,inspect,importlib
    source=inspect.getsource(importlib.import_module('twm_v27.model'))
    root=ast.parse(source)
    imports=[n.module for n in ast.walk(root) if isinstance(n,ast.ImportFrom)]
    assert 'twm.oracle' not in imports and 'twm_v27.data' not in imports


def test_action_roles_relabel_invariant_and_effect_writer_sparse():
    atom=Atom('novel',( 'a','b'))
    before=World({'a':'thing','b':'thing'},frozenset(),{})
    after=before.with_facts({atom})
    obs=Observation(before,after,Action('act',('a','b')),True)
    pat=next(iter(parse_changes(obs)))
    assert pat==Pattern('add','novel',(0,1))
    pred=apply_selection(before,Action('act',('a','b')),[pat])
    assert pred.facts==after.facts
    renamed=World({'x':'thing','y':'thing'},frozenset(),{})
    pred2=apply_selection(renamed,Action('act',('x','y')),[pat])
    assert pred2.facts=={Atom('novel',('x','y'))}
    assert before.facts==frozenset()


def test_no_rule_effect_enumeration_and_new_relation_generated():
    task=make_trial(random.Random(46),split='newtype')
    assert not task.target.rules[task.target_action.name].additions
    assert not task.target.rules[task.target_action.name].removals
    assert any(p.predicate not in {a.pred for a in task.target.facts}
               for p in task.causal_patterns if p.operation=='add')


def test_pure_syntax_never_pulls_truth():
    task=make_trial(random.Random(87),split='hidden')
    model=CausalEffectSelector()
    pats,logits=model(task.observations)
    assert len(pats)==len(logits)
    assert logits.requires_grad
    # Outcomes/labels not passed to the model.
    assert not hasattr(task.observations[0],'truth')


def test_no_controls_supported_but_no_causal_guarantee():
    task=make_trial(random.Random(88),split='obs',controls=0)
    chosen=intersection_minus_controls(task.observations)
    assert isinstance(chosen,frozenset)


def test_no_acted_observations_rejected():
    task=make_trial(random.Random(89),split='noact',controls=3)
    obs=[x for x in task.observations if not x.performed]
    with pytest.raises(ValueError):candidate_table(obs)


def test_action_signature_mismatch_rejected():
    task=make_trial(random.Random(90),split='mismatch',acted=3)
    obs=list(task.observations)
    one=obs[0]
    obs[0]=Observation(one.before,one.after,Action('different',one.action.args),one.performed)
    with pytest.raises(ValueError):candidate_table(obs)


def test_interventions_identifiability_requires_assumption():
    # Identical visible observations can be explained by (a) genuine causality
    # or (b) confound perfectly correlated with the action. The pattern labels
    # cannot be recovered from these observations without extra experiments.
    task=make_trial(random.Random(91),split='amb',difficulty='observational',
                    acted=5,controls=0,seen_prob=1)
    obs=task.observations
    assert candidate_table(obs)==candidate_table(tuple(reversed(obs)))
    assert all(x.performed for x in obs)
    assert len(task.causal_patterns)>0


def test_inference_can_abstain_on_ambiguity():
    task=make_trial(random.Random(93),split='cautious')
    model=CausalEffectSelector()
    tr=V27Transition(model,ambiguity_band=.5)
    out,valid,diag=tr.predict_audited(task.observations,task.target,task.target_action)
    assert valid and diag['status']=='partial_ambiguous'
    assert out.facts==task.target.facts


def test_deterministic_data_generation_for_replay():
    t1=make_trial(random.Random(97),split='deterministic')
    t2=make_trial(random.Random(97),split='deterministic')
    assert t1==t2


def test_checkpoint_load_smoke():
    from pathlib import Path
    from twm_v27.model import load
    p=Path('checkpoints/twm_v27_multiobs.pt')
    if not p.exists():pytest.skip('checkpoint not trained yet')
    model=load(str(p))
    task=make_trial(random.Random(1001),split='smoke')
    out=model.discover(task.observations)
    assert len(out['all'])>=1


def test_matched_pairs_same_initial_world_and_noise():
    t=make_trial(random.Random(105),split='paired',acted=4,controls=4,
                 difficulty='control_copy',paired=True)
    groups={}
    for o in t.observations:
        groups.setdefault(o.group_id,{})[o.performed]=o
    assert len(groups)==4
    for group in groups.values():
        assert group[False].before == group[True].before
        assert group[False].action==group[True].action
    from twm_v27.baselines import paired_difference
    assert paired_difference(t.observations)==t.causal_patterns


def test_matched_label_pairing_order_invariant():
    t=make_trial(random.Random(106),split='matched',acted=5,controls=5,paired=True)
    m=CausalEffectSelector()
    p1,z1=m(t.observations)
    p2,z2=m(tuple(reversed(t.observations)))
    assert p1==p2 and torch.allclose(z1,z2,atol=1e-6)


def test_bad_pair_counts_rejected():
    with pytest.raises(ValueError):
        make_trial(random.Random(107),split='unmatched',acted=4,controls=3,paired=True)


def test_default_without_control_abstains():
    from twm_v27.model import V27Transition
    trial=make_trial(random.Random(501),split='noctrl',controls=0)
    model=CausalEffectSelector()
    w,valid,audit=V27Transition(model).predict_audited(trial.observations,trial.target,trial.target_action)
    assert audit['status']=='insufficient_controls'
    assert w==trial.target and valid is None


def test_multiobs_rollout_without_truth_and_with_controllers():
    from twm_v27.chain_data import chain_episode
    from twm_v27.rollout import MultiObsRollout
    from twm_v27.model import V27Transition,load
    from twm_v26.sparse import load as load_validity
    from pathlib import Path
    p=Path('checkpoints/twm_v27_multiobs.pt')
    if not p.exists():pytest.skip('checkpoint not available')
    task=chain_episode(random.Random(700),length=3)
    model=V27Transition(load(str(p)),load_validity())
    trace=MultiObsRollout(model).run(task.initial,task.requests)
    assert len(trace.steps)<=3
    assert task.initial.facts==frozenset({next(iter(task.initial.facts))})
    # Truth is evaluation-only; it is never passed into the model.
    assert all(not hasattr(r,'truth') for r in task.requests)


def test_strong_paired_baseline_equal_to_causal_labels_in_perfect_design():
    from twm_v27.baselines import paired_any_difference
    for i in range(40):
        trial=make_trial(random.Random(i+2918),split=f'pair_{i}',acted=5,controls=5,
                         noises=14,paired=True,difficulty='shifted',seen_prob=.85)
        # No data leakage: this is a control algorithm operating only on PUBLIC
        # treated/control trajectories, not the hidden causal label.
        assert paired_any_difference(trial.observations)==trial.causal_patterns


def test_truncated_chain_denies_next_action_when_precondition_not_produced():
    from twm_v27.chain_data import chain_episode
    from twm_v27.rollout import MultiObsRollout
    from twm_v27.model import load,V27Transition
    from twm_v26.sparse import load as load_validity
    from pathlib import Path
    if not Path('checkpoints/twm_v27_multiobs.pt').exists():pytest.skip('needs checkpoint')
    task=chain_episode(random.Random(701),length=3)
    initial=task.initial.with_facts(set())
    trace=MultiObsRollout(V27Transition(load('checkpoints/twm_v27_multiobs.pt'),
                                       load_validity())).run(initial,task.requests)
    assert len(trace.steps)==3
    assert all(step.valid is False and step.status=='invalid_action' for step in trace.steps)
    assert not trace.final.facts
