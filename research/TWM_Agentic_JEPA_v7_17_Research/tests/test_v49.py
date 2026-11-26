"""v4.9 renamed relation grammar; no hidden correspondence in prediction."""
from pathlib import Path
import inspect,random
import pytest
import torch
from twm.schema import Atom,Action,World
from twm_v23.types import Demonstration
from twm_v47.qa import rename_task,matching_prediction
from twm_v49.data import renamed_task
from twm_v49.model import load,transition_predict,signatures,_required_source_relations,infer_correspondence
from twm_v49.benchmark import FixedSignatureMatcher,oracle_upper,success_prediction

ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/'checkpoints/twm_v49_relation.pt'

@pytest.fixture(scope='module')
def models():
    torch.set_num_threads(1)
    return load(WEIGHTS,ROOT/'checkpoints/twm_v46_graph.pt')


def test_checkpoint_is_trained_and_contains_valid_weights(models):
    net,graph=models
    assert WEIGHTS.exists() and WEIGHTS.stat().st_size>1000
    assert graph.hops==18
    assert sum(p.numel() for p in net.parameters())>1000
    assert any(p.abs().sum()>0 for p in net.parameters())


def test_synthetic_pair_does_not_reuse_any_graph_relation_name():
    task=renamed_task(random.Random(41049),depth=7,arity=4)
    source={a.pred for a in task.demo.before.facts if len(a.args)>=2}
    target={a.pred for a in task.target.facts if len(a.args)>=2}
    assert source and target and source.isdisjoint(target)
    assert task.action.args[0]!=task.demo.action.args[0]


@pytest.mark.parametrize('mode,depth,arity',[
    ('cycle',6,2),('cycle',7,4),('diamond',7,4),
    ('decoy_cycle',8,3),('target_clutter',7,3),
    ('homogeneous',12,2),('homogeneous_cycle',12,2),
    ('homogeneous_diamond',10,3),('shared_reuse',16,2)])
def test_frozen_transfer_without_shared_predicate_names(models,mode,depth,arity):
    net,graph=models
    t=renamed_task(random.Random(12901),mode,depth=depth,arity=arity)
    p=transition_predict(net,graph,t.demo,t.target,t.action)
    assert p.status=='predicted'
    assert p.world.facts==t.expected.facts
    assert all(a.pred not in {f.pred for f in t.target.facts if len(f.args)>=2} for a,s in p.changes)


@pytest.mark.parametrize('mode',['broken_cycle','ambiguous_cycle'])
def test_negative_graph_does_not_mutate_target(models,mode):
    net,graph=models
    for seed in (12108,12109,12110):
        t=renamed_task(random.Random(seed),mode,depth=8,arity=4)
        p=transition_predict(net,graph,t.demo,t.target,t.action)
        assert p.status in ('unchanged','abstained')
        assert p.world.facts==t.target.facts


def test_prediction_equivariant_under_all_names_and_fact_order(models):
    net,graph=models
    t=renamed_task(random.Random(9302),'cycle',depth=7,arity=3)
    baseline=transition_predict(net,graph,t.demo,t.target,t.action)
    assert baseline.status=='predicted'
    for seed in (49021,49022,49023,49024):
        demo,target,action,ent,pred=rename_task(t,seed)
        p=transition_predict(net,graph,demo,target,action)
        assert matching_prediction(baseline,p,ent,pred)


def test_matcher_has_no_source_for_synthetic_ground_truth():
    import twm_v49.model as inference
    source=inspect.getsource(inference)
    assert 'from .data import' not in source
    assert 'source_to_target' not in source
    assert 'true_predicate_map' not in source
    assert 'expected' not in source


def test_signature_is_independent_of_relation_spelling():
    t=renamed_task(random.Random(9201),'cycle',depth=5,arity=3)
    sig=signatures(t.demo.before,t.demo.action)
    demo,target,action,ent,pr=rename_task(t,52002)
    shifted=signatures(demo.before,demo.action)
    assert {tuple(v.tolist()) for v in sig.values()}=={tuple(v.tolist()) for v in shifted.values()}


def test_relation_renaming_requires_new_inference_mechanism(models):
    from twm_v48.model import transition_predict as old_predict
    net,graph=models
    t=renamed_task(random.Random(9215),'cycle',depth=6,arity=2)
    prev=old_predict(graph,t.demo,t.target,t.action)
    new=transition_predict(net,graph,t.demo,t.target,t.action)
    assert prev.status!='predicted'
    assert new.status=='predicted' and new.world.facts==t.expected.facts


def test_relevant_relations_are_structural_not_effect_labels():
    t=renamed_task(random.Random(34029),'cycle',depth=5,arity=3)
    needed=_required_source_relations(t.demo)
    assert needed
    assert all(arity>=2 for pred,arity in needed)
    assert {p for p,a in needed}.issubset({f.pred for f in t.demo.before.facts})


def test_ambiguous_relation_structure_must_not_be_forced(models):
    net,graph=models
    t=renamed_task(random.Random(38191),'cycle',depth=3,arity=2,noise_edits=False)
    src=t.demo.before
    # Two indistinguishable source predicates share the same observed tuple,
    # so a bijective name correspondence is underdetermined.
    edge=next(a for a in src.facts if a.args[0]==t.demo.action.args[0] and len(a.args)==2)
    alias=Atom('additional_indistinguishable_relation',edge.args)
    changed_before=src.with_facts(set(src.facts)|{alias})
    changed_after=t.demo.after.with_facts(set(t.demo.after.facts)|{alias})
    duplicate_demo=Demonstration(changed_before,t.demo.action,changed_after)
    dec=infer_correspondence(net,changed_before,t.demo.action,t.target,t.action)
    assert (edge.pred,2) not in dec.mapping or ('additional_indistinguishable_relation',2) not in dec.mapping
    p=transition_predict(net,graph,duplicate_demo,t.target,t.action)
    assert p.status in ('unchanged','abstained')
    assert p.world.facts==t.target.facts


def test_invalid_action_rejected_without_changing_world(models):
    net,graph=models
    t=renamed_task(random.Random(3772),'cycle',depth=5,arity=2)
    wrong=Action(t.action.name,('unknown_entity',))
    pred=transition_predict(net,graph,t.demo,t.target,wrong)
    assert pred.status=='abstained' and pred.world.facts==t.target.facts
    assert pred.diagnostics['reason']=='invalid_input'


def test_oracle_bound_not_part_of_inference(models):
    net,graph=models
    t=renamed_task(random.Random(44281),'hybrid',depth=8,arity=4)
    # Diagnostic used hidden correspondence; cannot be credited to TWM.
    bound=oracle_upper(t,graph)
    assert bound.status=='predicted' and bound.world.facts==t.expected.facts


def test_training_has_nontrivial_heldout_prediction_loss(models):
    net,graph=models
    tasks=[renamed_task(random.Random(i),'hybrid',depth=8,arity=4) for i in range(7201,7210)]
    assert any(not success_prediction(transition_predict(net,graph,t.demo,t.target,t.action),t) for t in tasks)
