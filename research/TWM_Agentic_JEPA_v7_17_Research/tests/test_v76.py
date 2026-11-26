"""v7.6 multi-law arbitration & safety boundary tests."""
from dataclasses import replace
import pytest
import torch
from twm_v76.world import make_case,reference_transition,reference_winner,apply_choice,validate
from twm_v76.inference import predict,select
from twm_v76.train import load,annotate
from twm_v76.evaluate import renaming_equivariance,priority_counterfactual

@pytest.fixture(scope='module')
def net():
    torch.set_num_threads(1)
    return load('checkpoints_v76/checkpoint_762.pt')

def test_multiple_competing_laws_exist():
    cases=[make_case(80000+k) for k in range(80)]
    conflicts=0
    for m in cases:
        valid,index=annotate(m)
        conflicts+=int(valid.sum()>1)
        assert index>=0
    assert conflicts>=15

def test_conflicting_priorities_cannot_tie():
    m=make_case(81111)
    broken=replace(m,proposals=(replace(m.proposals[0],priority=m.proposals[1].priority),*m.proposals[1:]))
    with pytest.raises(ValueError):validate(broken)

def test_reference_applies_exactly_one_proposal():
    for k in range(25):
        m=make_case(82200+k)
        assert reference_transition(m)==apply_choice(m,reference_winner(m))

def test_training_labels_supervise_highest_valid_priority():
    for k in range(25):
        m=make_case(82300+k)
        labels,winner_idx=annotate(m)
        valid=[(m.proposals[j].priority,j) for j,p in enumerate(m.proposals) if labels[j*30:(j+1)*30].sum()>0]
        # 6-entity worlds have 30 bindings per law.
        truewinner=reference_winner(m)
        if truewinner is not None:
            assert truewinner[0]==max(valid)[1]

def test_no_teacher_called_during_inference(monkeypatch,net):
    import twm_v76.world as w
    import twm_v75.world as old
    m=make_case(82400);before=predict(net,m)
    def fail(*args,**kwargs):raise AssertionError('Teacher invoked at inference')
    for name in ('reference_winner','reference_transition'):
        monkeypatch.setattr(w,name,fail)
    for name in ('reference_transition','truth','numeric_legal','labels'):
        monkeypatch.setattr(old,name,fail)
    assert predict(net,m)==before

def test_decoder_does_not_clamp_invalid_neural_choice():
    m=make_case(82401,all_invalid=True)
    # Pick a numerically illegal effect explicitly, simulating a wrong neural output.
    from twm_v75.world import numeric_legal,enumerate_bindings
    from twm_v76.world import single_cases
    illegal=None
    for i,c in enumerate(single_cases(m)):
        for k,(u,v,w) in enumerate(enumerate_bindings(c)):
            if not numeric_legal(c,u,v):illegal=(i,k);break
        if illegal:break
    assert illegal is not None
    result,_=apply_choice(m,illegal)
    assert any(x<0 or x>cap for x,cap in zip(result.stocks,result.capacities))

def test_pretrained_base_frozen(net):
    assert all(not p.requires_grad for p in net.base.parameters())
    assert any(p.requires_grad for p in net.validity.parameters())

def test_model_uses_multiple_laws(net):
    m=make_case(82500)
    logits,valid,locations=net(m)
    assert len(locations)==len(m.proposals)*len(m.state.entities)*(len(m.state.entities)-1)
    assert len(logits)==len(locations)+1
    assert valid.shape[0]==len(locations)

def test_equivariance(net):
    got=renaming_equivariance(net,82600,count=8)
    assert got['equivariant']==8

def test_priority_counterfactual_genuine(net):
    result=priority_counterfactual(net,82700,count=10)
    assert result['discriminating_pairs']==10
    assert result['prediction_changed']>0
