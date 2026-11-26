"""Demo WITHOUT an oracle; a measured result must be supplied by the caller."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from twm_v44.active import AdaptiveResearcher
from twm_v42.runtime import load_base

if __name__=='__main__':
    torch.set_num_threads(1)
    model=load_base('checkpoints/twm_v41_compositional.pt')
    x=np.array([[-1,-1,-1],[-1,1,-1],[1,-1,-1],[1,1,-1],[1,-1,1]],dtype=np.float32)
    y=np.array([-1,-1,1,1,-1],dtype=np.float32)
    researcher=AdaptiveResearcher(model,x,y,seed=22)
    probe=researcher.choose()
    print('Suggested external experiment:',probe.conditions,'status:',probe.status)
    print('No measurements fabricated; no world state updated.')
    print('Provide the real measured -1/+1 to researcher.observe(probe, measured_outcome).')
    print('Local fitted coefficients:',len(researcher.adapter.model.weight))
