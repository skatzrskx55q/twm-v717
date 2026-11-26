"""Explicit exact-state + abstention benchmarks, with reproducible seeds.

A symbolic graph alignment control is implemented HERE (evaluation only),
never called by twm_v46.model. It traverses both graphs exhaustively in tandem
up to depth; this is a strong handcrafted baseline for the corridor dataset.
"""
import argparse,json,random
import numpy as np
from pathlib import Path
import torch
from .data import sample_task
from .model import transition_predict,observed_changes,adjacency
from .train import load
from twm.schema import Atom


def symbolic_control(task):
    """Evaluation-only type-aware exact cross-world graph reachability.

    This uses observable labels, NEVER hidden entity mapping / causal edit labels,
    and is not called by the neural inference module. Unlike the model, this
    applies explicit Boolean graph propagation (a strong algorithmic baseline).
    """
    sids=tuple(sorted(task.demo.before.entities))
    tids=tuple(sorted(task.target.entities))
    si={s:i for i,s in enumerate(sids)};ti={t:i for i,t in enumerate(tids)}
    from .model import adjacency
    import torch
    se=adjacency(task.demo.before,sids,'cpu')
    te=adjacency(task.target,tids,'cpu')
    mats=[(se[k].numpy().astype('int8'),te[k].numpy().astype('int8'))
          for k in se.keys() & te.keys()]
    state=np.zeros((len(sids),len(tids)),dtype='bool')
    for a,b in zip(task.demo.action.args,task.action.args):
        state[si[a],ti[b]]=True
    seen=state.copy()
    for _ in range(9):  # match neural model capacity; NEVER read hidden task depth
        new=np.zeros_like(state)
        for sm,tm in mats:
            new|=((sm @ state.astype('int8') @ tm.T)>0)
        seen|=new
        state=new
    edits=[]
    for atom,sign in observed_changes(task.demo):
        args=[]
        for a in atom.args:
            opts=[b for j,b in enumerate(tids) if seen[si[a],j] and
                  task.demo.before.entities[a]==task.target.entities[b]]
            if len(opts)!=1:break
            args.append(opts[0])
        if len(args)!=len(atom.args):continue
        edits.append((Atom(atom.pred,tuple(args)),sign))
    facts=set(task.target.facts)
    for atom,sign in edits:
        if sign==1:facts.add(atom)
        else:facts.discard(atom)
    return task.target.with_facts(facts)


def benchmark(weights='checkpoints/twm_v46_graph.pt',seed=46800,cases=60,out=None):
    torch.set_num_threads(1)
    m=load(weights)
    rng=random.Random(seed)
    conditions=[('depth2',2,2,'valid'),('depth4',4,3,'valid'),
                ('depth6_ood',6,3,'valid'),('arity4_ood',3,4,'valid'),
                ('near_match_decoy',5,3,'valid'),
                ('depth7_arity4_ood',7,4,'valid'),('broken',4,3,'broken'),('mismatched',4,3,'mismatched'),
                ('ambiguous',3,2,'ambiguous')]
    results={}
    with torch.no_grad():
        for name,depth,arity,mode in conditions:
            n=correct=abstain=symbolic_correct=0
            statuses={};samples=[]
            for k in range(cases):
                t=sample_task(rng,depth=depth,arity=arity,distractors=4,noise_edits=True,mode=mode,effects=2,decoy=(name=='near_match_decoy'))
                pred=transition_predict(m,t.demo,t.target,t.action)
                good=pred.status=='predicted' and pred.world.facts==t.expected.facts if mode=='valid' else pred.status in ('abstained','unchanged')
                correct+=int(good);n+=1;abstain+=int(pred.status=='abstained')
                statuses[pred.status]=statuses.get(pred.status,0)+1
                if mode=='valid':symbolic_correct+=int(symbolic_control(t).facts==t.expected.facts)
                if k<5:samples.append({'k':k,'model_status':pred.status,'successful':bool(good)})
            results[name]={'cases':n,'successful':correct,'accuracy':round(correct/n,4),
                           'abstained':abstain,'statuses':statuses,
                           'symbolic_exact':symbolic_correct if mode=='valid' else None,
                           'samples':samples}
    payload={'seed':seed,'training_weights':str(weights),'evaluation':results,
             'metrics_note':'valid: exact final state only if status=predicted; broken/ambiguous: correct refusal, NOT exact-state success',
             'limitations':'controlled corridor graph grammar; support effects copied; no target effect candidates; not proof of open-world causal inference'}
    if out:
        Path(out).parent.mkdir(parents=True,exist_ok=True)
        Path(out).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    return payload

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--weights',default='checkpoints/twm_v46_graph.pt')
    a.add_argument('--seed',type=int,default=46800);a.add_argument('--cases',type=int,default=60)
    a.add_argument('--out',default='experiments/v46/benchmark_a.json')
    c=a.parse_args();z=benchmark(c.weights,c.seed,c.cases,c.out)
    print('\n'.join(f'{k:24s} {v["successful"]}/{v["cases"]}   baseline={v["symbolic_exact"]}' for k,v in z['evaluation'].items()))
