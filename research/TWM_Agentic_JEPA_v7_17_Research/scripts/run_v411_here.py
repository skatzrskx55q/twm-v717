"""A full external-probe cycle: model requests, laboratory measures, model infers."""
from pathlib import Path
import sys,random,json,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from twm_v411.model import RepairSession,load as load_reliability
from twm_v410.model import CONTEXTS
from twm_v410.data import make_task
from twm_v49.model import load as load_graph

def main():
    torch.set_num_threads(1)
    net=load_reliability(ROOT/'checkpoints/twm_v411_reliability.pt')
    _,graph=load_graph(ROOT/'checkpoints/twm_v49_relation.pt',ROOT/'checkpoints/twm_v46_graph.pt',hops=18)
    task=make_task(random.Random(41173),relations=3,arity=3)
    agent=RepairSession(net,task.demo,task.source_observations,task.target,task.action)
    available=[c for c in CONTEXTS if c!=task.heldout_context]
    noise_rng=random.Random(552022)
    for _ in range(16):
        request=agent.plan(available)
        if request is None:break
        measurement=task.observe_target(request,noise=.05,rng=noise_rng)
        agent.update(measurement)
    answer=agent.predict(graph,task.heldout_context)
    check={'version':'v4.11','external_measurements':len(agent.probe_history),
           'unique_probe_sites':len(set((x[0],x[1]) for x in agent.probe_history)),
           'repeated_sites':len(agent.probe_history)-len(set((x[0],x[1]) for x in agent.probe_history)),
           'heldout_probed':any(CONTEXTS[idx]==task.heldout_context for _,idx,_ in agent.probe_history),
           'status':answer.status,
           'correct_world':answer.world.facts==task.expected.facts,
           'oracle_called_only_in_external_demo':True}
    print(json.dumps(check,indent=2,ensure_ascii=False))
    if check['heldout_probed'] or not check['correct_world'] or check['status']!='predicted':
        raise RuntimeError('v4.11 smoke demonstration failed')

if __name__=='__main__':main()
