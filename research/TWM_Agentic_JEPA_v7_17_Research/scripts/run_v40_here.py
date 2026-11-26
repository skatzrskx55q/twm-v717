"""TWM v4.0 CPU demonstration. External synthetic environment ONLY in script."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from twm_v38.model import MODES
from twm_v40.model import load
from twm_v40.benchmark import heldout_task


def main():
    torch.set_num_threads(1)
    agent=load(ROOT/'checkpoints')
    # Separate synthetic truth generator is an OUTSIDE experimental environment.
    task=heldout_task(406000,4,(True,False,False),'binary','xor')
    source=task.observations
    observed=[source[0],source[1],source[2]]
    print('Start: 3 observed modes. Query mode:',(True,False,False))
    while len(observed)<8:
        mode=agent.propose_probe(observed,task.contexts)
        if mode is None:break
        ix=MODES.index(mode)
        if source[ix] in observed:
            raise RuntimeError('Probe repeated an already observed mode')
        observed.append(source[ix]) # EXTERNAL measurement supplied to agent.
        print('Asked external experiment for mode',mode,'observed modes',len(observed))
    prediction=agent.predict(observed,task.target,task.action,task.contexts)
    hypotheses=agent.propose_hypotheses(observed,task.contexts)
    print('Result status:',prediction.status,'applied facts:',prediction.applied)
    print('Correct complete next state?',prediction.world.facts==task.truth.facts)
    print('Predicted mismatch vs former catalog:',
          [round(h['catalog_mismatch_probability'],3) for h in hypotheses])
    print('Limited result: all 8 modes were measured; this does not establish'
          ' an ability to predict a new, never-observed mode.')
    return int(prediction.world.facts!=task.truth.facts)

if __name__=='__main__':raise SystemExit(main())
