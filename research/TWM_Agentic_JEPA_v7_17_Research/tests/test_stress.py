import random
import pytest
from twm_v2.stress import near_miss_pair
from twm.oracle import step

@pytest.mark.parametrize('k,d',[(1,0),(3,20),(6,60),(12,90)])
def test_distractor_negative_pairs(k,d):
    for seed in (11,51,101):
        pos,neg,action,tp,tn=near_miss_pair(random.Random(seed),k,d)
        assert pos.entities==neg.entities and pos.rules==neg.rules
        assert step(pos,action)[1] is True
        assert step(neg,action)[1] is False
        assert tp.facts!=tn.facts
