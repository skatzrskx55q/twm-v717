"""CPU demonstration: local synthetic evaluation; no Colab required."""
import json,torch,sys
from pathlib import Path
# Allow direct launch: python scripts/run_v39_here.py from project root.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from twm_v39.data import make_transfer
from twm_v39.model import load

def run():
    torch.set_num_threads(1)
    model=load()
    task=make_transfer(39301,hops=7,family='quaternary',mode=(True,False,True))
    before=task.target.facts
    out=model.predict(task.observations,task.target,task.action,task.contexts)
    print(json.dumps({'status':out.status,'chain_length':task.hops,'graph_arity':4,
                      'source_observations':len(task.observations),
                      'predicted_additions':[str(a) for a in sorted(out.world.facts-before)],
                      'predicted_deletions':[str(a) for a in sorted(before-out.world.facts)],
                      'exact_vs_separate_synthetic_truth':out.world.facts==task.truth.facts,
                      'audit':out.diagnostics},ensure_ascii=False,indent=2))
    return out
if __name__=='__main__':run()
