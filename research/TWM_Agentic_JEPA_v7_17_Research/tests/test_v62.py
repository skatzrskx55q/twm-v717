"""v6.2 independent architecture, decoding and numerical transfer tests."""
import inspect
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn
from twm_v61.world import NumericWorld, NumericAction, NumericLaw, read_features,permute
from twm_v62.model import ScalarQuantitativeTransition
from twm_v62.inference import predict
from twm_v62.evaluate import load,score_using,rollout_using
from twm_v61.scenarios import sample


def scenario():
    w=NumericWorld((4,4,2,0),(9,9,9,9),frozenset({(0,1)}),frozenset({(1,2)}),frozenset({(0,2)}))
    a=NumericAction(0,1,2,3,'transfer')
    return w,a,NumericLaw(True,True,True)


def test_three_neural_outputs_have_correct_shapes():
    w,a,l=scenario();net=ScalarQuantitativeTransition(width=32)
    x=torch.from_numpy(read_features(w,a,l));sign,magnitude=net(x)
    assert sign.shape==(4,3) and magnitude.shape==(4,)
    assert net.outcome_logits(x[:1]).shape==(1,2)


class FakeNeuralNet(nn.Module):
    def __init__(self,sign=2,magnitude=3.,accepted=True):
        super().__init__();self.dummy=nn.Parameter(torch.zeros(1))
        self.sign,self.magnitude,self.accepted=sign,magnitude,accepted
    def forward(self,x):
        logits=x.new_full((len(x),3),-10.)
        logits[:,self.sign]=10.
        return logits,x.new_full((len(x),),self.magnitude)
    def outcome_logits(self,x):
        return x.new_tensor([[-10.,10.] if self.accepted else [10.,-10.]]).repeat(len(x),1)


def test_neural_edit_decoding_is_neither_clipped_nor_hand_corrected():
    w,a,l=scenario();p=predict(FakeNeuralNet(sign=2,magnitude=6),w,a,l)
    assert p.stocks==(10,10,8,6) # all slots change, even though invalid
    assert p.stocks[0]>w.capacities[0]


def test_neural_event_rejection_preserves_all_fields():
    w,a,l=scenario();p=predict(FakeNeuralNet(accepted=False),w,a,l)
    assert p==w


def test_model_inference_cannot_use_reference_executor():
    import twm_v62.inference as mod
    source=inspect.getsource(mod)
    assert 'from twm_v61.teacher import' not in source and 'transition(' not in source


def test_checkpoint_is_permutation_equivariant():
    p=Path('checkpoints_v62/scalar_seed81.pt')
    if not p.exists():pytest.skip('checkpoints unavailable')
    m=load(p);w,a,l=scenario();pidx=(3,0,2,1)
    w2,a2=permute(w,a,pidx)
    v=predict(m,w,a,l)
    v2=predict(m,w2,a2,l)
    assert v2.stocks==tuple(v.stocks[i] for i in pidx)


def test_checkpoint_transfers_unseen_six_amount():
    p=Path('checkpoints_v62/scalar_seed81.pt')
    if not p.exists():pytest.skip('checkpoints unavailable')
    m=load(p)
    cases=[sample(np.random.default_rng(73001+i),9,18,6,6) for i in range(35)]
    r=score_using(m,cases)
    assert r['exact']>=29 and r['changed']>0


def test_seed82_can_roll_out_60_steps_without_oracle_states():
    p=Path('checkpoints_v62/scalar_seed82.pt')
    if not p.exists():pytest.skip('checkpoints unavailable')
    m=load(p);r=rollout_using(m,seed=9211,length=60,n=12)
    assert r['exact_steps']==60 and r['first_error_step'] is None
