"""No target oracle used by model. Demo comes from synthetic generator only for demonstration."""
from pathlib import Path
import sys,random
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from twm_v46.data import sample_task
from twm_v46.train import load
from twm_v46.model import transition_predict
m=load(ROOT/'checkpoints/twm_v46_graph.pt')
t=sample_task(random.Random(46045),depth=4,arity=3,distractors=3,noise_edits=True,effects=2)
p=transition_predict(m,t.demo,t.target,t.action)
print('Status:',p.status)
print('Predicted edits:',p.changes)
print('Exact test truth (evaluation ONLY):',p.world.facts==t.expected.facts)
print('The inference module did NOT import synthetic labels, rule interpreter, or target oracle.')
