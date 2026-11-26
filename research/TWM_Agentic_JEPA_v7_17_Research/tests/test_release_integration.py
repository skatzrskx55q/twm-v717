from pathlib import Path
import random
import pytest
from twm_v2.data import paired_worlds
from twm_v2.novel import novel_world
from twm_v2.train import load
from twm.oracle import step as truth


@pytest.mark.skipif(not Path('checkpoints/twm_v2.pt').exists(),reason='checkpoint absent')
def test_trained_checkpoint_counterfactual_release():
    model=load()
    for split in ('train','swap','new'):
        for seed in (10,20,30,40,50):
            pos,neg,action,truth_pos,truth_neg=paired_worlds(random.Random(seed),split)
            pred_pos,p_ok,_=model.predict(pos,action)
            pred_neg,n_ok,_=model.predict(neg,action)
            assert p_ok and not n_ok
            assert pred_pos.facts==truth_pos.facts
            assert pred_neg.facts==truth_neg.facts


@pytest.mark.skipif(not Path('checkpoints/twm_v2.pt').exists(),reason='checkpoint absent')
def test_absent_and_unconditional_rules_distinct():
    model=load()
    for seed in range(5):
        pos,action=novel_world(random.Random(seed),k=0,distractors=10,valid=True)
        neg,act2=novel_world(random.Random(seed),k=0,distractors=10,valid=False)
        assert truth(pos,action)[1] and not truth(neg,act2)[1]
        assert model.predict(pos,action)[1] and not model.predict(neg,act2)[1]
