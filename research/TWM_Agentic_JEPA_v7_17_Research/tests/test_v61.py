"""v6.1 unit and research diagnostic tests; numerical target is TEACHER-only."""
from dataclasses import replace
from pathlib import Path
import inspect
import numpy as np
import pytest
import torch
from torch import nn
from twm_v61.world import (NumericWorld, NumericAction,NumericLaw, read_features,
                           validate,permute,MAX_AMOUNT)
from twm_v61.teacher import transition
from twm_v61.model import QuantitativeTransition,GatedQuantitativeTransition
from twm_v61.inference import predict,is_physically_valid
from twm_v61.scenarios import sample,xy


def example():
    w=NumericWorld((4,3,7,2),(10,10,10,10),frozenset({(0,1)}),
         frozenset({(1,2)}),frozenset({(0,2)}),('agent','src','dst','spare'))
    a=NumericAction(0,1,2,2,'transfer')
    return w,a,NumericLaw(True,True,True)


def test_reference_transfer_changes_only_source_and_sink():
    w,a,r=example();new,event=transition(w,a,r)
    assert event and new.stocks==(4,1,9,2)
    assert (new.owns,new.links,new.nearby)==(w.owns,w.links,w.nearby)


def test_reference_denies_not_enough_resource():
    w,a,r=example();w=replace(w,stocks=(4,1,7,2))
    new,event=transition(w,a,r)
    assert not event and new==w


def test_reference_denies_exceeding_capacity():
    w,a,r=example();w=replace(w,stocks=(4,3,9,2))
    new,event=transition(w,a,r)
    assert not event and new==w


def test_counterfactual_law_flips_result_without_changing_state():
    w,a,r=example();w=replace(w,owns=frozenset())
    w_yes,yes=transition(w,a,NumericLaw(False,True,True))
    w_no,no=transition(w,a,NumericLaw(True,True,True))
    assert yes and not no and w_yes.stocks!=(w_no.stocks)


def test_other_actions_are_distinct():
    w,a,r=example()
    c,ok=transition(w,replace(a,op='consume'),r)
    p,ok2=transition(w,replace(a,op='produce'),r)
    assert ok and ok2 and c.stocks==(4,1,7,2) and p.stocks==(4,3,9,2)


def test_source_validation_rejects_invalid_world():
    w,a,r=example()
    with pytest.raises(ValueError): validate(replace(w,stocks=(4,30,7,2)),a,r)


def test_features_retain_raw_uncombined_conditions():
    w,a,r=example()
    data=read_features(w,a,r)
    assert data.shape==(4,23)
    assert all(np.array_equal(data[i,2:7],data[0,2:7]) for i in range(4))
    assert data[3,7:10].tolist()==[0.,0.,0.]
    assert data[1,7:10].tolist()==[1.,0.,0.]
    assert data[2,7:10].tolist()==[0.,1.,0.]


def test_consistent_relabeling_of_features():
    w,a,r=example(); permutation=(2,0,3,1)
    w2,a2=permute(w,a,permutation)
    assert np.allclose(read_features(w2,a2,r),read_features(w,a,r)[list(permutation)])
    y,_=transition(w,a,r);y2,_=transition(w2,a2,r)
    assert y2.stocks==tuple(y.stocks[i] for i in permutation)


def test_permutation_rejects_partial_mapping():
    w,a,_=example()
    with pytest.raises(ValueError):permute(w,a,(1,2,3,3))


def test_generator_contains_accepts_and_denials():
    rng=np.random.default_rng(121)
    samples=[sample(rng,6,9) for _ in range(300)]
    events=[transition(*s)[1] for s in samples]
    assert 40<sum(events)<260


def test_tensor_dataset_contains_supervised_edits():
    x,y,e=xy(np.random.default_rng(123),600)
    assert len(x)==len(y)==len(e) and x.shape[1]==23
    assert set(np.unique(e).tolist())=={0,1}
    assert (y==MAX_AMOUNT).any() and (y!=MAX_AMOUNT).any()


def test_models_have_valid_output_shape():
    w,a,r=example()
    x=torch.from_numpy(read_features(w,a,r))
    for net in (QuantitativeTransition(16),GatedQuantitativeTransition(16)):
        assert tuple(net(x).shape)==(4,13)
        if hasattr(net,'outcome_logits'):assert tuple(net.outcome_logits(x).shape)==(4,2)


def test_inference_does_not_import_reference_teacher():
    import twm_v61.inference as inf
    s=inspect.getsource(inf)
    assert 'from .teacher import' not in s and 'from twm_v61.teacher import' not in s
    assert 'transition(' not in s


class ForcedDelta(nn.Module):
    def __init__(self,gated=False):
        super().__init__();self.stub=nn.Parameter(torch.zeros(1));self.gated=gated
    def forward(self,x):
        logits=x.new_full((len(x),13),-100)
        logits[:,MAX_AMOUNT+5]=100
        return logits


class ForcedDeltaGated(ForcedDelta):
    def outcome_logits(self,x):
        return x.new_tensor([[5.,-5.]]).repeat(len(x),1)

def test_no_hidden_physical_repair_of_neural_edits():
    w,a,r=example()
    pred=predict(ForcedDelta(),w,a,r)
    assert pred.stocks==tuple(s+5 for s in w.stocks)
    assert not is_physically_valid(pred)


def test_neural_outcome_head_drives_rejection_without_oracle():
    w,a,r=example()
    model=ForcedDeltaGated()
    assert predict(model,w,a,r).stocks==w.stocks


def test_checkpoint_loads_and_is_permutation_equivariant():
    p=Path('checkpoints_v61/quant_gated_seed71.pt')
    if not p.exists():pytest.skip('Research checkpoint not mounted')
    c=torch.load(p,weights_only=True,map_location='cpu')
    m=GatedQuantitativeTransition(c['width']);m.load_state_dict(c['state_dict'])
    w,a,r=example();w2,a2=permute(w,a,(3,2,0,1))
    p1=predict(m,w,a,r).stocks;p2=predict(m,w2,a2,r).stocks
    assert p2==(p1[3],p1[2],p1[0],p1[1])
