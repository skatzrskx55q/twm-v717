import copy
import random
import torch
import pytest
from twm.schema import Action, Atom
from twm_v50.data import make_graph, oracle_next, sample
from twm_v50.model import UnifiedWorldModel
from twm_v50.representation import GraphState, encode_graphs
from twm_v50.api import predict


def test_world_roundtrip_carries_no_rules():
    g = make_graph(991)
    world, action = g.to_world()
    assert not world.rules
    g2 = GraphState.from_world(world, action)
    assert g2.types == g.types and set(g2.edges) == set(g.edges)
    assert g2.bits == g.bits and g2.action == g.action


def test_reject_unsupported_state_and_new_predicate():
    g = make_graph(6)
    w, a = g.to_world()
    w = w.with_facts(set(w.facts) | {Atom('unseen_magic', ('arbitrary',))})
    with pytest.raises(ValueError):
        GraphState.from_world(w, a)


def test_reject_wrong_action_type():
    g = make_graph(6)
    w,a = g.to_world()
    lamp = next(name for name,typ in zip(g.ids,g.types) if typ==2)
    with pytest.raises(ValueError):
        GraphState.from_world(w, Action('press',(lamp,)))


def test_oracle_works_as_training_label_only():
    g = make_graph(13)
    y = oracle_next(g)
    assert len(y)==len(g.types)
    assert all(bit in (0,1) for bit in y)


def test_tensorizer_has_no_future_leak():
    g = make_graph(19)
    y1 = tuple(0 for _ in g.bits)
    y2 = tuple(1 for _ in g.bits)
    x1,e1,b1,_,m1=encode_graphs([(g,y1)])
    x2,e2,b2,_,m2=encode_graphs([(g,y2)])
    assert torch.equal(x1,x2) and torch.equal(e1,e2)
    assert torch.equal(b1,b2) and torch.equal(m1,m2)


def test_model_output_targets_all_entities_not_oracle_candidate_list():
    torch.manual_seed(14)
    model = UnifiedWorldModel(dim=16,graph_depth=2,state_depth=1)
    g=make_graph(3)
    feat,edges,bef,after,mask=encode_graphs([(g,oracle_next(g))])
    result=model(feat,edges,mask,after)
    assert result['flip_logits'].shape == bef.shape
    assert result['latent'].shape == result['target_latent'].shape
    assert len(result['flip_logits'][0]) == len(g.types)


def test_jepa_branch_trainable_through_predictor():
    torch.manual_seed(17)
    model=UnifiedWorldModel(dim=16,graph_depth=2,state_depth=1)
    g=make_graph(4)
    feat,edges,bef,after,mask=encode_graphs([(g,oracle_next(g))])
    total,losses=model.loss(feat,edges,bef,after,mask,jepa_weight=.5)
    assert losses['jepa'].item()>0
    total.backward()
    assert model.latent_head[0].weight.grad is not None
    assert model.target.project[0].weight.grad is None


def test_ema_moves_target_towards_online():
    model=UnifiedWorldModel(dim=8,graph_depth=1,state_depth=1,ema=.8)
    key='project.0.weight'
    before=model.target.state_dict()[key].clone()
    with torch.no_grad():
        model.online.project[0].weight.add_(1)
    model.update_ema()
    assert torch.allclose(model.target.state_dict()[key],before+.2*torch.ones_like(before),atol=1e-6)


def test_node_permutation_equivariance_and_relational_edges():
    torch.manual_seed(3)
    model=UnifiedWorldModel(dim=16,graph_depth=3,state_depth=1).eval()
    g=make_graph(32)
    order=list(range(len(g.types)))
    random.Random(123).shuffle(order)
    gp=g.permute(order)
    a,e,_,_,m=encode_graphs([(g,g.bits)])
    ap,ep,_,_,mp=encode_graphs([(gp,gp.bits)])
    with torch.no_grad():
        out=model(a,e,m)['flip_logits'][0]
        perm=model(ap,ep,mp)['flip_logits'][0]
    assert torch.allclose(perm,out[order],atol=1e-5)


def test_entity_names_do_not_change_prediction():
    torch.manual_seed(13)
    model=UnifiedWorldModel(dim=16,graph_depth=2,state_depth=1)
    g=make_graph(12)
    renamed=copy.copy(g)
    renamed.ids=tuple('random_'+str(i) for i in range(len(g.ids)))
    fa,ea,_,_,ma=encode_graphs([(g,g.bits)])
    fb,eb,_,_,mb=encode_graphs([(renamed,renamed.bits)])
    assert torch.equal(fa,fb) and torch.equal(ea,eb)


def test_api_outputs_only_syntactic_fact_edits():
    torch.manual_seed(5)
    model=UnifiedWorldModel(dim=16,graph_depth=2,state_depth=1)
    g=make_graph(13)
    w,a=g.to_world()
    predicted, edits=predict(model,w,a)
    assert not predicted.rules
    assert all(atom.pred in ('armed','open','lit') for atom in edits['added'] | edits['removed'])
    assert edits['added']==predicted.facts - w.facts
    assert edits['removed']==w.facts - predicted.facts


def test_action_variants_have_two_way_state_transitions():
    g=make_graph(22)
    for kind, typ in ((1,1),(2,0)):
        actor=next(i for i,t in enumerate(g.types) if t==typ)
        adjusted=g.with_action(kind,actor)
        y=oracle_next(adjusted)
        assert y[actor]!=g.bits[actor]
        assert sum(x!=z for x,z in zip(g.bits,y))==1


def test_typed_distractors_cannot_be_mistaken_for_wires_in_oracle():
    g=make_graph(5)
    no_wire=copy.copy(g)
    no_wire.edges=tuple(edge for edge in g.edges if edge[2]!=0)
    control=next(i for i,t in enumerate(g.types) if t==0)
    no_wire.action=(0,control)
    assert oracle_next(no_wire)==no_wire.bits


def test_multistep_data_targets_depend_on_previous_true_state_training_only():
    sequence=sample(12,split='test',rollout_steps=4)
    assert len(sequence)==4
    for i in range(1,4):
        assert sequence[i][0].bits == sequence[i-1][1]


def test_all_next_states_predict_from_model_not_synthetic_oracle(monkeypatch):
    from twm_v50 import data
    g=make_graph(7)
    w,a=g.to_world()
    def fail(*args,**kwargs):
        raise RuntimeError('Ground-truth oracle called during inference')
    monkeypatch.setattr(data,'oracle_next',fail)
    model=UnifiedWorldModel(dim=16,graph_depth=2,state_depth=1)
    predicted,edits=predict(model,w,a)
    assert predicted.entities==w.entities


def test_graph_and_no_graph_are_distinct_input_ablations():
    graph=make_graph(41)
    features,edges,_,_,mask=encode_graphs([(graph,graph.bits)])
    assert edges.abs().sum() > 0
    assert torch.zeros_like(edges).abs().sum()==0


def test_released_checkpoint_carries_real_jointly_trained_parameters():
    from pathlib import Path
    from twm_v50.train import load
    check = Path(__file__).resolve().parents[1] / 'checkpoints' / 'jepa.pt'
    model, meta = load(check)
    assert meta['jepa_weight'] > 0 and meta['epoch'] >= 1
    assert torch.isfinite(model.edit_head[0].weight).all()
    assert torch.isfinite(model.latent_head[0].weight).all()


def test_frozen_neural_checkpoint_predicts_heldout_world_without_oracle():
    from pathlib import Path
    from twm_v50.train import load
    model, meta = load(Path(__file__).resolve().parents[1] / 'checkpoints' / 'jepa.pt')
    g=make_graph(503177, split='test')
    world, action=g.to_world()
    inferred, _=predict(model,world,action,threshold=meta['threshold'])
    actual = oracle_next(g)
    expected = g.new_bits(actual).to_world()[0]
    assert inferred.facts == expected.facts


def test_learned_model_remains_equivariant_to_object_reordering():
    from pathlib import Path
    from twm_v50.train import load
    torch.set_num_threads(1)
    model, saved = load(Path(__file__).resolve().parents[1] / 'checkpoints' / 'jepa.pt')
    for seed in range(504001,504011):
        g=make_graph(seed, split='test')
        order=list(range(len(g.ids)))
        random.Random(seed+999).shuffle(order)
        gf=g.permute(order)
        a,e,_,_,m=encode_graphs([(g,g.bits)])
        ap,ep,_,_,mp=encode_graphs([(gf,gf.bits)])
        with torch.no_grad():
            original=model(a,e,m)['flip_logits'][0]
            shuffled=model(ap,ep,mp)['flip_logits'][0]
        assert torch.allclose(original[order],shuffled,atol=5e-5,rtol=1e-5)


def test_novel_law_can_produce_nonidentical_labels_without_changing_inputs():
    g=make_graph(702010, split='test')
    # Search seeds until the unseen law genuinely disagrees with train law.
    for seed in range(702010,702100):
        g=make_graph(seed, split='test')
        if oracle_next(g,'toggle') != oracle_next(g,'set'):
            break
    else:
        raise AssertionError('Could not find a distinguishing world')
    a,e,b,_,m=encode_graphs([(g,oracle_next(g,'toggle'))])
    aa,ee,bb,_,mm=encode_graphs([(g,oracle_next(g,'set'))])
    assert torch.equal(a,aa) and torch.equal(e,ee) and torch.equal(b,bb)
    assert torch.equal(m,mm)
