"""TWM v4.9 self-contained CPU demo: independent names for source and target predicates."""
from pathlib import Path
import sys,random
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from twm_v49.data import renamed_task
from twm_v49.model import load,transition_predict

def main():
    torch.set_num_threads(1)
    model,graph=load(ROOT/'checkpoints/twm_v49_relation.pt',
                     ROOT/'checkpoints/twm_v46_graph.pt',hops=18)
    t=renamed_task(random.Random(70049),'cycle',depth=6,arity=4,
                   effects=1,noise_edits=True)
    src={a.pred for a in t.demo.before.facts if len(a.args)>=2}
    dst={a.pred for a in t.target.facts if len(a.args)>=2}
    assert not (src&dst),'graph relation vocabulary must be independently renamed'
    pred=transition_predict(model,graph,t.demo,t.target,t.action)
    print('TWM v4.9 independent graph relation names demonstration')
    print('source relation types:',len(src),'target relation types:',len(dst),
          'shared structural names:',len(src&dst))
    print('status:',pred.status,'confidence:',round(pred.confidence,4))
    print('predicted changes:',pred.changes)
    print('exact state:',pred.world.facts==t.expected.facts)
    if pred.status!='predicted' or pred.world.facts!=t.expected.facts:
        raise SystemExit('demonstration not reproduced')
    print('Important: synthetic expected state read by demo ONLY to grade result.')

if __name__=='__main__':main()
