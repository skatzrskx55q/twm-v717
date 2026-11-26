"""v5.4 acceptance checks: external entity pointers and honest boundaries."""
from pathlib import Path
import inspect
import json
import torch
import pytest
from twm.schema import Atom, World, Action
from twm_v54.world import RelationalRule, validate
from twm_v54.scenarios import sample, eight_step_story
from twm_v54.holdout import independent_world, assess, single_fact_counterfactuals, ablations
from twm_v54.teacher import reference_selected, reference_next
from twm_v54.model import RelationalPointer
from twm_v54.inference import encode, collate, predict, rollout

ROOT=Path(__file__).resolve().parents[1]


def trained(s='seed55_pretrained'):
    ck=torch.load(ROOT/'checkpoints'/f'v54_{s}.pt',weights_only=True,map_location='cpu')
    m=RelationalPointer(**ck['config'])
    m.load_state_dict(ck['state_dict']);m.eval()
    return m


def test_no_teacher_dependency_or_hidden_reference_transition(monkeypatch):
    from twm_v54 import teacher, inference, model
    monkeypatch.setattr(teacher,'reference_next',lambda *_: (_ for _ in ()).throw(RuntimeError('No oracle')))
    monkeypatch.setattr(teacher,'reference_selected',lambda *_: (_ for _ in ()).throw(RuntimeError('No oracle')))
    for mod in (inference,model):
        src=inspect.getsource(mod)
        assert 'from .teacher' not in src
        assert 'reference_next(' not in src
        assert 'reference_selected(' not in src
    w,a=independent_world(9_100_004)
    p,log=predict(trained(),w,a)
    assert p.facts!=w.facts and len(log['selected'])>0


def test_free_variable_is_not_action_parameter():
    w,a=independent_world(9_100_004)
    r=validate(w,a)
    assert r.free_var not in r.params
    assert len(a.args)==2
    expected=reference_selected(w,a)
    assert all(target not in a.args for target in expected)
    actual,_=predict(trained(),w,a)
    assert actual.facts==reference_next(w,a).facts


def test_predictions_use_observed_relations_not_object_positions():
    w,a=independent_world(9_100_013)
    m=trained()
    pred,log=predict(m,w,a)
    inverse=dict(reversed(tuple(w.entities.items())))
    reordered=World(inverse,w.facts,w.rules)
    actual,ordered_log=predict(m,reordered,a)
    assert pred.facts==actual.facts and log['selected']==ordered_log['selected']


def test_prediction_equivariant_to_arbitrary_entity_relabel():
    w,a=independent_world(9_100_017)
    mapping={name:f'obj_{i*303+23}' for i,name in enumerate(reversed(sorted(w.entities)))}
    def relabel(f):return Atom(f.pred,tuple(mapping[v] for v in f.args))
    other=World({mapping[k]:v for k,v in w.entities.items()},frozenset(map(relabel,w.facts)),w.rules)
    other_action=Action(a.name,tuple(mapping[n] for n in a.args))
    p,_=predict(trained(),w,a)
    p2,_=predict(trained(),other,other_action)
    assert frozenset(map(relabel,p.facts))==p2.facts


def test_multi_step_autonomy_eight_steps():
    w,actions=eight_step_story()
    for name in ('seed54','seed55_pretrained','seed56_pretrained'):
        results=rollout(trained(name),w,actions)
        oracle=[];state=w
        for a in actions:
            state=reference_next(state,a);oracle.append(state)
        assert len(results)==8
        assert all(a.facts==b.facts for a,b in zip(results,oracle))
        assert Atom('opened',('north',)) in results[-1].facts
        assert Atom('opened',('west',)) in results[-1].facts
        assert Atom('opened',('east',)) in results[-1].facts
        assert Atom('locked',('south',)) in results[-1].facts


def test_manual_counterfactual_one_fact_changes_target_selection():
    m=trained()
    w,a=independent_world(9_100_006)
    rule=w.rules[a.name]
    from twm_v54.world import instantiate
    target=reference_selected(w,a)[0]
    missing=instantiate(rule.conditions[0],rule,a,target)
    alt=w.with_facts(w.facts-{missing})
    p1,_=predict(m,w,a);p2,_=predict(m,alt,a)
    assert p1.facts==reference_next(w,a).facts
    assert p2.facts==reference_next(alt,a).facts
    assert p1.facts!=p2.facts


def test_holdout_repeated_variables_independent_generator():
    r=assess(trained(),count=25,family='repeated')
    assert r['exact']==25 and r['tp']>0 and r['fp']==0


def test_holdout_four_arity_not_trained_end_to_end():
    r=assess(trained(),count=25,family='four')
    assert r['exact']==25 and r['tp']>0


def test_holdout_single_premise_new_family():
    r=assess(trained(),count=25,family='single')
    assert r['exact']==25


def test_counterfactual_pairs_multiple_worlds():
    r=single_fact_counterfactuals(trained(),count=25)
    assert r=={'both_exact':25,'changed_predictions':25,'total':25}


def test_ablation_removing_individual_comparisons_destroys_target_selection():
    r=ablations(trained(),count=30)
    assert r['none']['pointer_exact']==30
    assert r['predicate']['pointer_exact']<10
    assert r['argument']['pointer_exact']<10


def test_untrained_model_not_trusted_and_bad_seed_recorded():
    recorded=json.loads((ROOT/'results_v54'/'seed55.json').read_text())
    assert recorded['evaluation']['in_distribution']['exact']==2
    assert recorded['evaluation']['in_distribution']['pointer_exact']==0


def test_one_free_variable_bound_is_explicit():
    w,a=independent_world(9_100_000)
    r=w.rules[a.name]
    invalid=RelationalRule(r.action,r.params,r.free_var,
                           r.conditions+(Atom('path',('target','unknown_intermediate')),),
                           r.additions,r.removals)
    bad=World(w.entities,w.facts,{a.name:invalid})
    with pytest.raises(ValueError,match='Undeclared rule variable'):
        encode(bad,a)


def test_entity_and_fact_capacity_are_explicit():
    w,a=sample(83,targets=33)
    with pytest.raises(ValueError,match='bounded pointer capacity'):
        encode(w,a)


def test_rule_effects_cannot_be_contradictory():
    w,a=independent_world(9_100_021)
    r=w.rules[a.name]
    bad=RelationalRule(r.action,r.params,r.free_var,r.conditions,r.additions,r.additions)
    with pytest.raises(ValueError,match='Conflicting effect'):
        encode(World(w.entities,w.facts,{a.name:bad}),a)


def test_inference_features_do_not_supply_clause_satisfaction():
    w,a=independent_world(9_100_020)
    q=encode(w,a)
    assert q.features.shape[-1]==10
    assert q.features.shape[0]==len(w.entities)
    assert q.features.shape[1]==len(w.rules[a.name].conditions)
    assert q.features.shape[2]==len(w.facts)
    # For any target-condition, some facts match predicate while mismatch args.
    assert ((q.features[...,0]==1)&(q.features[...,2:6].sum(-1)==0)).any()


def test_batch_padding_does_not_change_prediction():
    m=trained();w,a=independent_world(9_100_012)
    w2,a2=sample(74,targets=5)
    q,q2=encode(w,a),encode(w2,a2)
    with torch.no_grad():
        alone=m(*collate([q]))[0,:len(q.entities)]
        together=m(*collate([q,q2]))[0,:len(q.entities)]
    assert torch.allclose(alone,together,atol=1e-5,rtol=1e-5)
