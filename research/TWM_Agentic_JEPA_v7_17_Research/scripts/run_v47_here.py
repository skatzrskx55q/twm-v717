"""Run v4.7 without a simulated 'next state' in inference."""
from pathlib import Path
import sys,random
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from twm_v46.data import sample_task  # demo construction ONLY
from twm_v47.model import load,transition_predict
from twm_v47.qa import rename_task,matching_prediction


def main():
    model=load(ROOT/'checkpoints/twm_v46_graph.pt')
    task=sample_task(random.Random(937),depth=4,arity=4,effects=1,noise_edits=False)
    pred=transition_predict(model,task.demo,task.target,task.action)
    d,w,a,ent,pr=rename_task(task,47001)
    renamed=transition_predict(model,d,w,a)
    equal=matching_prediction(pred,renamed,ent,pr)
    print('Original status:',pred.status)
    print('Renamed status:',renamed.status)
    print('Exact equivariance:',equal)
    print('Exact synthetic target state:', pred.world.facts==task.expected.facts)
    assert equal and pred.world.facts==task.expected.facts

if __name__=='__main__':main()
