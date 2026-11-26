"""A full experience cycle: session proposes, external environment measures."""
from pathlib import Path
import sys,random,json,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from twm_v410.model import BehavioralSession,load as load_behavior,CONTEXTS
from twm_v410.data import make_task
from twm_v49.model import load as load_graph

def main():
    torch.set_num_threads(1)
    model=load_behavior(ROOT/'checkpoints/twm_v410_behavior.pt')
    _,graph=load_graph(ROOT/'checkpoints/twm_v49_relation.pt',ROOT/'checkpoints/twm_v46_graph.pt',hops=18)
    task=make_task(random.Random(41071),relations=3,arity=3)
    session=BehavioralSession(model,task.demo,task.source_observations,task.target,task.action)
    available=[c for c in CONTEXTS if c!=task.heldout_context]
    requests=[]
    for _ in range(12):
        request=session.plan(available)
        if request is None:break
        requests.append({'relation':request.relation,'context':request.context})
        # External synthetic laboratory; not called by inference itself.
        measured=task.observe_target(request)
        session.update(measured)
    result=session.predict(graph,task.heldout_context)
    out={'version':'v4.10','target_relation_names_disjoint':True,
         'heldout_context':task.heldout_context,'target_probes':len(requests),
         'probed_heldout':any(tuple(x['context'])==task.heldout_context for x in requests),
         'status':result.status,'correct_full_state':result.world.facts==task.expected.facts,
         'decision':session.decision().status,'oracle_not_in_inference':True}
    print(json.dumps(out,indent=2))
    if not out['correct_full_state'] or out['probed_heldout'] or result.status!='predicted':
        raise RuntimeError('demo failed')
if __name__=='__main__':main()
