"""CPU demonstration, manual observations and manually supplied measurement."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from twm_v42.runtime import load_base
from twm_v43.active import ActiveFalsifier

root=Path(__file__).resolve().parents[1]
torch.set_num_threads(1)
model=load_base(root/'checkpoints/twm_v41_compositional.pt')
# These records are illustrative measured events, NOT outputs from an oracle in inference.
obs=np.array([[-1,-1,-1],[-1,1,-1],[1,-1,-1],[1,1,-1],[0,0,0]],dtype=np.float32)
# Replace the 5th row with a valid measured binary condition.
obs[4]=[-1,-1,1]
labels=np.array([-1,-1,-1,1,1],dtype=np.float32)
planner=ActiveFalsifier(model,obs,labels,seed=11)
probe=planner.choose('active')
print('Proposed real experiment:',probe)
print('No measurement has been fabricated; current status:',planner.state())
# In production, call planner.observe(probe, actual_measured_outcome) *after*
# a real experiment. Demo stops before any external outcome is known.
assert not probe.may_update_world
assert planner.state()['probes_measured']==0
