"""v6.5 training-data, runtime-boundary and checkpoint smoke tests."""
import ast
from pathlib import Path
import numpy as np
import torch
from torch import nn
from twm_v61.world import NumericWorld,NumericAction,NumericLaw
from twm_v63.world import JointLaw,REL_MODES
from twm_v63.inference import predict
from twm_v63.evaluate import load
from twm_v65.scenarios import contrastive_cases


def scene():
    w=NumericWorld((6,3,1,0),(12,12,12,12),frozenset({(0,1)}),
                   frozenset({(1,2)}),frozenset({(0,2)}))
    a=NumericAction(0,1,2,1,'transfer')
    return w,a,JointLaw(NumericLaw(True,True,True),'move_owner')


def test_four_counterfactual_policies_same_world_and_action():
    cases=contrastive_cases(112245,base_worlds=6)
    assert len(cases)==24
    for start in range(0,len(cases),4):
        family=cases[start:start+4]
        assert [c[2].relation_mode for c in family]==list(REL_MODES)
        assert all(c[0]==family[0][0] and c[1]==family[0][1] and c[2].numeric==family[0][2].numeric
                   for c in family)
        assert all(c[4]==family[0][4] for c in family)


def test_runtime_code_is_oracle_free():
    for name in ('twm_v63/inference.py','twm_v63/model.py','twm_v62/model.py'):
        parsed=ast.parse(Path(name).read_text())
        imports=[]
        for node in ast.walk(parsed):
            if isinstance(node,ast.ImportFrom):imports.append(node.module or '')
            elif isinstance(node,ast.Import):imports.extend(a.name for a in node.names)
        assert not any('teacher' in mod or 'reference_next' in mod for mod in imports)


def test_mixed_checkpoints_predict_joint_state_and_have_different_weights():
    torch.set_num_threads(1)
    w,a,l=scene()
    m1=load('checkpoints_v65/joint_mixed_seed654.pt')
    m2=load('checkpoints_v65/joint_mixed_seed655.pt')
    p1=predict(m1,w,a,l)
    p2=predict(m2,w,a,l)
    assert len(p1.stocks)==len(w.stocks) and len(p2.stocks)==len(w.stocks)
    assert all(isinstance(getattr(p1,k),frozenset) for k in ('owns','links','nearby'))
    assert any(not torch.equal(a,b) for a,b in zip(m1.edge_head.parameters(),m2.edge_head.parameters()))


def test_neural_inference_does_not_programmatically_clamp_invalid_resource():
    w,a,l=scene()
    class IntentionallyWrong(nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy=nn.Parameter(torch.tensor(1.))
        def numeric_outputs(self,slots):
            n=len(slots)
            signs=torch.full((n,3),-10.)
            signs[:,2]=10.
            return signs,torch.full((n,),100.)
        def event_logits(self,actor_rows):
            return torch.tensor([[0.,10.]])
        def edge_logits(self,slots,pairs,extras):
            output=torch.zeros((len(pairs),3))
            output[:,0]=10.
            return output
    predicted=predict(IntentionallyWrong(),w,a,l)
    assert any(s>c for s,c in zip(predicted.stocks,predicted.capacities))


def test_new_audit_interval_is_disjoint_from_training_and_development():
    from twm_v65.fresh_audit import audit
    import inspect
    src=inspect.getsource(audit)
    assert all(str(seed) in src for seed in [990001,990301,990501,990701,995001])
    from twm_v65.train_mixed import train
    code=inspect.getsource(train)
    assert '910000' in code and '955000' in code
