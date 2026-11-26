"""v2.6 regression checks — autonomous state feedback, never teacher forcing."""
import random, inspect, sys
from functools import lru_cache
from twm.schema import Atom, World, Action, Rule
from twm_v23.types import Demonstration
from twm_v26.data import make_episode
from twm_v26.rollout import AutonomousRollout,Request
from twm_v26.sparse import load, SparseAdaptiveAligner,edge_list


@lru_cache(maxsize=1)
def model():
    import torch
    torch.set_num_threads(2)
    return load()


def test_inference_code_cannot_call_truth_engine():
    import twm_v26.rollout as mod
    src=inspect.getsource(mod)
    assert 'oracle' not in '\n'.join(line for line in src.splitlines() if line.lstrip().startswith(('from','import')))
    assert 'from .data ' not in src and 'Task' not in src


def test_sparse_loader_no_training_oracle_import_in_fresh_process():
    import subprocess
    code="import sys;from twm_v26.sparse import load;load();assert 'twm.oracle' not in sys.modules"
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,timeout=30)
    assert result.returncode==0,(result.stdout,result.stderr)


def test_episode_has_dependency_and_missing_future_conditions():
    e=make_episode(random.Random(91),length=5,kind='linked')
    assert e.validity==(True,)*5
    for future in e.requests[1:]:
        rule=e.initial.rules[future.action.name]
        cond=Atom(rule.conditions[0].pred,
                 (future.action.args[0],future.action.args[-1]))
        assert cond not in e.initial.facts


def test_autonomous_three_to_six_action_chains():
    for length in (3,4,6):
        e=make_episode(random.Random(291+length),length=length,kind='linked')
        trace=AutonomousRollout(model()).run(e.initial,e.requests)
        assert trace.status=='complete' and len(trace.steps)==length
        assert [s.state.facts for s in trace.steps]==[w.facts for w in e.truths]


def test_rule_switch_blocks_then_restores_action_without_oracle():
    e=make_episode(random.Random(802),length=6,switched=True)
    t=AutonomousRollout(model()).run(e.initial,e.requests)
    assert e.validity[3:5]==(False,True)
    assert [s.valid for s in t.steps]==list(e.validity)
    assert [s.state.facts for s in t.steps]==[w.facts for w in e.truths]


def test_two_condition_and_rules_have_content_not_names():
    for mode in ('conjunction_present','conjunction_missing'):
        e=make_episode(random.Random(801),length=6,condition_mode=mode)
        t=AutonomousRollout(model()).run(e.initial,e.requests)
        assert [s.valid for s in t.steps]==list(e.validity)
        assert all(s.state.facts==w.facts for s,w in zip(t.steps,e.truths))
        if mode=='conjunction_missing':assert e.validity[-1] is False


def test_if_first_action_omitted_second_is_not_allowed():
    e=make_episode(random.Random(180),length=4)
    second=e.requests[1]
    t=AutonomousRollout(model()).run(e.initial,(second,))
    assert len(t.steps)==1 and not t.steps[0].valid
    assert t.final.facts==e.initial.facts


def test_input_world_unchanged_by_recurrent_rollout():
    e=make_episode(random.Random(199),length=4)
    initial=e.initial.copy()
    t=AutonomousRollout(model()).run(e.initial,e.requests)
    assert e.initial.facts==initial.facts
    assert e.initial.entities==initial.entities
    assert e.initial.rules==initial.rules
    assert t.final is not e.initial


def test_model_works_on_untrained_relation_depths():
    e=make_episode(random.Random(201),length=4,hop_range=(5,8),distractors=2)
    t=AutonomousRollout(model()).run(e.initial,e.requests)
    assert t.status=='complete'
    assert [s.state.facts for s in t.steps]==[w.facts for w in e.truths]


def test_synthetic_schema_renaming_invariance_of_entire_rollout():
    e=make_episode(random.Random(543),length=3)
    def rename_world(world,renames):
        return World({renames.get(x,x):v for x,v in world.entities.items()},
                     frozenset(Atom(f.pred,tuple(renames.get(x,x) for x in f.args))
                               for f in world.facts),dict(world.rules))
    names={x:f'p_{k}' for k,x in enumerate(sorted(e.initial.entities))}
    renamed_initial=rename_world(e.initial,names)
    reqs=tuple(Request(req.demonstration,
                       Action(req.action.name,tuple(names[x] for x in req.action.args)),
                       req.rule_update,req.tag)
               for req in e.requests)
    t=AutonomousRollout(model()).run(renamed_initial,reqs)
    expected=rename_world(e.truths[-1],names)
    assert t.final.facts==expected.facts


class AlwaysAmbiguous:
    def predict_audited(self,demo,target,action):
        return target.copy(),True,.51,{'status':'partial_ambiguous',
             'reasoning_steps':1,'applied_edits':0,
             'abstained_edits':[{'reason':'entity_alignment_ambiguous'}]}


def test_ambiguous_predictions_do_not_silently_propagate():
    dummy=World({'x':'entity'},frozenset(),{})
    act=Action('try',('x',))
    demo=Demonstration(dummy,act,dummy)
    req=Request(demo,act)
    r=AutonomousRollout(AlwaysAmbiguous())
    t=r.run(dummy,(req,req),on_ambiguity='stop')
    assert t.status=='partial_ambiguous_stopped' and len(t.steps)==1
    t=r.run(dummy,(req,req),on_ambiguity='continue')
    assert t.status=='partial_ambiguous_continued' and len(t.steps)==2
    assert t.steps[1].caution


def test_invalid_ambiguity_policy_rejected():
    import pytest
    e=make_episode(random.Random(23),length=2)
    with pytest.raises(ValueError):
        AutonomousRollout(model()).run(e.initial,e.requests,on_ambiguity='guess')


def test_ternary_relation_grammar_heldout():
    e=make_episode(random.Random(65012),length=4,hop_range=(5,8),link_arity=3)
    t=AutonomousRollout(model()).run(e.initial,e.requests)
    assert t.status=='complete' and t.final.facts==e.truths[-1].facts


def test_transformed_graph_edges_are_genuinely_ternary():
    e=make_episode(random.Random(333),length=4,link_arity=3)
    assert any(len(a.args)==3 and '_edge_' in a.pred for a in e.initial.facts)
    assert any(len(a.args)==3 and '_edge_' in a.pred for a in e.requests[0].demonstration.before.facts)
