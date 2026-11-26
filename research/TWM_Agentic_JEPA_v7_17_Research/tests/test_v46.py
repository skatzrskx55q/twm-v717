import inspect,random
import torch
from twm.schema import Atom
from twm_v46.data import sample_task
from twm_v46.model import AnalogicalGraphTransition,transition_predict,observed_changes
from twm_v46.train import loss_on_task

def test_structures_arities():
    rng=random.Random(124)
    for n in [2,3,4]:
        t=sample_task(rng,depth=3,arity=n,effects=2)
        assert all(len(a.args)<=4 for a in t.target.facts)
        assert len(t.causal_edits)==2

def test_copy_not_target_candidates():
    t=sample_task(random.Random(3),depth=3,arity=2,effects=1)
    causal=next(iter(t.causal_edits))
    assert causal.pred not in {a.pred for a in t.target.facts}

def test_model_training_gradients():
    torch.manual_seed(1);m=AnalogicalGraphTransition(hops=4)
    t=sample_task(random.Random(4),depth=2,arity=2,effects=2)
    loss=loss_on_task(m,t);loss.backward()
    assert m.scorer[0].weight.grad is not None
    assert m.edit_gate[0].weight.grad is not None

def test_signature_opaque_and_permutation():
    t=sample_task(random.Random(90),depth=3,arity=4,effects=2)
    m=AnalogicalGraphTransition(hops=4)
    a=m(t.demo,t.target,t.action)
    assert len(a['target_entities'])==len(t.target.entities)
    assert all(x.shape[0]==len(t.target.entities) for rows in a['pointers'] for x in rows)

def test_no_semantic_oracle_in_predictor():
    import twm_v46.model as mod
    src=inspect.getsource(mod)
    assert 'from twm.oracle' not in src
    assert 'candidate_atoms(' not in src
    assert 'from twm_v46.data' not in src

def test_conservative_untrained_refusal():
    t=sample_task(random.Random(14),depth=3,arity=2,mode='ambiguous')
    m=AnalogicalGraphTransition(hops=4)
    p=transition_predict(m,t.demo,t.target,t.action)
    assert p.status in ('abstained','unchanged','predicted')
    if p.status=='abstained':assert p.world.facts==t.target.facts

def test_broken_unmatched_expected_unchanged():
    t=sample_task(random.Random(7),depth=3,arity=3,mode='broken')
    assert t.target.facts==t.expected.facts


def test_decoy_and_predicate_mismatch():
    a=sample_task(random.Random(90),depth=4,arity=3,mode='valid',decoy=True)
    b=sample_task(random.Random(91),depth=4,arity=3,mode='mismatched')
    assert len(a.target.entities)>len(a.demo.before.entities)-2
    assert b.target.facts==b.expected.facts


def test_trained_predictor_and_renaming():
    from pathlib import Path
    from twm.schema import Action,World
    from twm_v23.types import Demonstration
    from twm_v46.train import load
    root=Path(__file__).resolve().parents[1]
    model=load(root/'checkpoints/twm_v46_graph.pt')
    t=sample_task(random.Random(901),depth=3,arity=4,effects=2)
    first=transition_predict(model,t.demo,t.target,t.action)
    assert first.status=='predicted' and first.world.facts==t.expected.facts
    names={e:f'renamed_{j:04d}' for j,e in enumerate(reversed(list(t.demo.before.entities)+list(t.target.entities)))}
    def world(w):
        return World({names[k]:v for k,v in w.entities.items()},
                     frozenset(Atom(f.pred,tuple(names[e] for e in f.args)) for f in w.facts),{})
    d=Demonstration(world(t.demo.before),Action(t.demo.action.name,(names[t.demo.action.args[0]],)),world(t.demo.after))
    q=world(t.target)
    second=transition_predict(model,d,q,Action(t.action.name,(names[t.action.args[0]],)))
    assert second.status=='predicted'
    assert second.world.facts==frozenset(Atom(f.pred,tuple(names[e] for e in f.args)) for f in first.world.facts)

def test_neural_two_step_state_persists():
    """Each prediction consumes the previous *predicted* world, never truth."""
    from pathlib import Path
    from twm_v23.types import Demonstration
    from twm_v46.train import load
    model=load(Path(__file__).resolve().parents[1]/'checkpoints/twm_v46_graph.pt')
    t=sample_task(random.Random(4666),depth=3,arity=2,effects=1,noise_edits=False)
    p1=transition_predict(model,t.demo,t.target,t.action)
    assert p1.status=='predicted'
    assert p1.world.facts==t.expected.facts
    extra=Atom('separate_new_effect',(next(iter(t.causal_edits)).args[0],))
    d2=Demonstration(t.demo.before,t.demo.action,
                     t.demo.before.with_facts(set(t.demo.before.facts)|{extra}))
    p2=transition_predict(model,d2,p1.world,t.action)
    assert p2.status=='predicted'
    assert p1.world.facts <= p2.world.facts
    assert len(p2.world.facts-p1.world.facts)==1


def test_relational_predicate_renaming_equivariant():
    from pathlib import Path
    from twm.schema import World
    from twm_v23.types import Demonstration
    from twm_v46.train import load
    model=load(Path(__file__).resolve().parents[1]/'checkpoints/twm_v46_graph.pt')
    t=sample_task(random.Random(937),depth=4,arity=4,effects=1,noise_edits=False)
    original=transition_predict(model,t.demo,t.target,t.action)
    preds=sorted({x.pred for x in t.demo.before.facts|t.demo.after.facts|t.target.facts})
    ren={p:f'NEW_PRED_{len(preds)-k}' for k,p in enumerate(preds)}
    def world(w):
        return World(dict(w.entities),frozenset(Atom(ren.get(f.pred,f.pred),f.args) for f in w.facts),{})
    d=Demonstration(world(t.demo.before),t.demo.action,world(t.demo.after))
    moved=transition_predict(model,d,world(t.target),t.action)
    assert original.status==moved.status=='predicted'
    assert moved.world.facts==frozenset(Atom(ren.get(f.pred,f.pred),f.args) for f in original.world.facts)
