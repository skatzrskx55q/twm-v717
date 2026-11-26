"""Executable evidence loop. Synthetic task is ONLY an external laboratory."""
from pathlib import Path
import sys,random,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from twm_v410.data import make_task
from twm_v410.model import CONTEXTS
from twm_v49.model import load as load_graph
from twm_v412.model import load,JointDiscoverySession
from twm_v412.benchmark import external_measurement

def run(seed=41223,budget=48):
    torch.set_num_threads(1)
    task=make_task(random.Random(seed),relations=3,arity=4,category='matched')
    model=load(ROOT/'checkpoints/twm_v412_joint.pt')
    _,graph=load_graph(ROOT/'checkpoints/twm_v49_relation.pt',
          ROOT/'checkpoints/twm_v46_graph.pt',hops=18)
    session=JointDiscoverySession(model,task.demo,task.target,task.action)
    allowed=tuple(c for c in CONTEXTS if c!=task.heldout_context)
    for _ in range(budget):
        req=session.plan(CONTEXTS,allowed,holdout_source=task.heldout_context)
        if req is None:break
        # The experiment's result is supplied by an EXTERNAL environment.
        session.update(external_measurement(task,req,noise=0.,rng=random.Random(seed)))
    dec=session.decision(task.heldout_context,neural_gate=True)
    final=session.predict(graph,task.heldout_context,neural_gate=True)
    data={'version':'v4.12','seed':seed,'budget':budget,'source_total':sum(p[0]=='source' for p in session.probe_history),
          'target_total':sum(p[0]=='target' for p in session.probe_history),
          'target_heldout_probed':any(side=='target' and CONTEXTS[idx]==task.heldout_context
            for side,_,idx,_ in session.probe_history),
          'status':final.status,'exact_state':final.world.facts==task.expected.facts,
          'decision':dec.diagnostic,
          'note':'Outcome oracle lives in external synthetic laboratory; no source or target profiles passed to inference'}
    print(json.dumps(data,indent=2,ensure_ascii=False))
    return data
if __name__=='__main__':run()
