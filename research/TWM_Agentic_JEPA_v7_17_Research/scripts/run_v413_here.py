"""Run from anywhere: python scripts/run_v413_here.py.
The synthetic environment executes requested experiments ONLY in this demo;
the inference module never imports hidden generator profiles.
"""
from __future__ import annotations
import random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from twm_v413.data import make_program_task
from twm_v413.model import ProgramDiscoverySession,load
from twm_v412.benchmark import external_measurement,fair_rng
from twm_v410.model import CONTEXTS
from twm_v49.model import load as load_graph

def main():
    t=make_program_task(random.Random(41371),relations=2,arity=4,kind='structured')
    neural=load(ROOT/'checkpoints/twm_v413_program.pt')
    _,graph=load_graph(ROOT/'checkpoints/twm_v49_relation.pt',
                        ROOT/'checkpoints/twm_v46_graph.pt',hops=18)
    session=ProgramDiscoverySession(neural,t.demo,t.target,t.action)
    available_source=CONTEXTS # true source intervention is available here
    available_target=tuple(c for c in CONTEXTS if c!=t.heldout_context)
    counts={}
    for step in range(48):
        request=session.plan(available_source,available_target,policy='program')
        if request is None:break
        if request.side=='target':assert request.context!=t.heldout_context
        key=(request.side,request.relation,request.context)
        rep=counts.get(key,0);counts[key]=rep+1
        # External lab receives the request; model only receives measured result.
        session.update(external_measurement(t,request,.0,
                  fair_rng(41371,'demo',0,request,rep)))
    decision=session.predict(graph,t.heldout_context,neural_gate=False)
    neural_view=session.neural_hypotheses()
    print('TWM v4.13 — самостоятельные запросы внешних экспериментов')
    print('Исходных измерений:',sum(q[0]=='source' for q in session.probe_history))
    print('Целевых измерений:',sum(q[0]=='target' for q in session.probe_history))
    print('Проверяемое целевое сочетание никогда не измерялось:',
          all(q[0]!='target' or CONTEXTS[q[2]]!=t.heldout_context for q in session.probe_history))
    print('Ведущие объяснения:',session.hypotheses().candidates[:3])
    print('Нейросетевые объяснения (диагностические):',neural_view[:3])
    print('Решение:',decision.status,'доверие:',round(decision.confidence,3))
    print('Точное конечное состояние:',decision.world.facts==t.expected.facts)
    return int(not (decision.status=='predicted' and decision.world.facts==t.expected.facts))
if __name__=='__main__':sys.exit(main())
