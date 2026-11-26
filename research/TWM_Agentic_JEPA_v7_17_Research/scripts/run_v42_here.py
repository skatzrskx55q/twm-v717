"""Smoke demo without needing Colab. No oracle imported into runtime."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from twm_v42.runtime import propose

root=Path(__file__).resolve().parents[1]
# An invented observation table and unmeasured query, not the law generator.
observations=np.array([[0,0,0],[0,1,0],[1,0,0],[1,1,0],[1,0,1],[0,1,1]],dtype=np.float32)
outcomes=np.array([0,0,0,1,1,0],dtype=np.float32)
X=torch.zeros(1,len(observations),8)
X[0,:,:3]=torch.tensor(observations*2-1)
y=torch.tensor(outcomes[None,:]*2-1)
q=torch.zeros(1,8);q[0,:3]=torch.tensor([1.,1.,1.])
res=propose(root/'checkpoints/twm_v41_compositional.pt',
            root/'checkpoints/twm_v42_reliability.pt',
            X,y,torch.ones(1,len(observations)),q,torch.tensor([3]))
print('Provisional diagnosis:',res[0])
assert not res[0]['may_update_world']
