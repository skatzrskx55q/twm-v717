"""Auditable diagnostic ablations. Never used in TWM inference."""
from __future__ import annotations
import json,random,argparse,time
from pathlib import Path
import torch
from .data import make_episode
from .rollout import AutonomousRollout,Request
from .sparse import load
from .benchmark import SymbolicComparator


def evaluate(n=16,seed=26412,output='results_v26/ablations.json'):
    torch.set_num_threads(min(torch.get_num_threads(),2))
    rng=random.Random(seed);m=load();r=AutonomousRollout(m)
    cats={name:{'original':0,'wrong_demo':0,'trigger_removed_second_invalid':0}
          for name in ('binary','ternary')}
    for label,arity in [('binary',2),('ternary',3)]:
        for j in range(n):
            task=make_episode(rng,length=4,hop_range=(1,4),
                              link_arity=arity,distractors=2)
            clean=r.run(task.initial,task.requests,on_ambiguity='continue')
            cats[label]['original']+=int(clean.final.facts==task.truths[-1].facts)
            shifted=tuple(Request(task.requests[(k+1)%len(task.requests)].demonstration,
                                  req.action,req.rule_update,req.tag)
                          for k,req in enumerate(task.requests))
            wrong=r.run(task.initial,shifted,on_ambiguity='continue')
            cats[label]['wrong_demo']+=int(wrong.final.facts==task.truths[-1].facts)
            second=r.run(task.initial,task.requests[1:2],on_ambiguity='continue')
            cats[label]['trigger_removed_second_invalid']+=int(not second.steps[0].valid)
    # Very small same-world strong symbolic control: hard path matching, with
    # neural legality. It is intentionally NOT an inference path of the model.
    sym_cases=[]
    reference=SymbolicComparator(m)
    for length in (4,6):
        rng1=random.Random(seed+length)
        for j in range(2):
            task=make_episode(rng1,length=length,hop_range=(1,4),distractors=1)
            neural=r.run(task.initial,task.requests,on_ambiguity='continue')
            sym=AutonomousRollout(reference).run(task.initial,task.requests,
                                                 on_ambiguity='continue')
            sym_cases.append({'length':length,
                 'neural_exact_final':neural.final.facts==task.truths[-1].facts,
                 'symbolic_exact_final':sym.final.facts==task.truths[-1].facts,
                 'symbolic_partial_status':sym.status})
    out={'seed':seed,'n_per_link_arity':n,'categories':cats,
         'strong_symbolic_small_control':sym_cases,
         'warnings':['Symbolic control uses a hand-coded path search and neural legality, and runs on only 4 episodes.',
                     'Wrong-demonstration ablation deliberately violates the causal support matching assumption.',
                     'All tasks share generator family; predicates and IDs vary, but not arbitrary rule semantics.',
                     'These tests do not establish neural superiority to symbolic graph search.']}
    p=Path(output);p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps({'categories':cats,'strong_symbolic_small_control':sym_cases},
                     ensure_ascii=False,indent=2),flush=True)
    return out


if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--n',type=int,default=16)
    pa.add_argument('--seed',type=int,default=26412)
    pa.add_argument('--output',default='results_v26/ablations.json')
    evaluate(**vars(pa.parse_args()))
