"""Paired local neural adaptation and oracle-informed symbolic controls.

IMPORTANT: this file is evaluation-only and imports the synthetic simulator.
Neither the neural inference code nor the local adaptive learner sees law names.
Queries are held out from every adaptation and model-selection step.
"""
import argparse
import json
from pathlib import Path
import torch
from twm_v50.train import load
from twm_v50.representation import encode_graphs
from .adaptive import LocalFineTunedWorldModel
from .experiments import world_views, external_next

LAWS=('toggle','set','parity','clear')


def neural_bits(model, samples, threshold):
    if not samples: return []
    f,e,old,_,mask=encode_graphs(samples)
    with torch.no_grad():
        guessed,_=model.predict_bits(f,e,mask,threshold=threshold)
    return [tuple(int(k) for k in guessed[i,:len(x.bits)].tolist())
            for i,(x,_) in enumerate(samples)]


def symbolic_candidate(support, query, error_rate=.04, confidence=.92):
    """Explicitly privileged baseline: tests a known finite law family.

    In inference, a true external experiment could fit one of these laws.
    This comparison provides an *oracle-grammar-informed control*, not a
    universally learnable law discoverer.
    """
    import math
    scores=[]
    for law in LAWS:
        mismatches=0; total=0
        for g, observed in support:
            candidate=external_next(g,law)
            mismatches+=sum(a!=b for a,b in zip(candidate,observed))
            total+=len(observed)
        scores.append(mismatches*math.log(error_rate)+(total-mismatches)*math.log(1-error_rate))
    maximum=max(scores)
    posterior=[math.exp(s-maximum) for s in scores]
    norm=sum(posterior); posterior=[p/norm for p in posterior]
    top=max(range(len(LAWS)),key=lambda i:posterior[i])
    if posterior[top]<confidence:
        return None,max(posterior)
    return external_next(query,LAWS[top]),posterior[top]


def measure(base,meta,seed,law, *, support_count=24,query_count=12,
            steps=35,noise=0, mode='full'):
    support,heldout=world_views(seed,law=law,support_count=support_count,
                                query_count=query_count,noise=noise)
    base_predictions=neural_bits(base,[(x,x.bits) for x,_ in heldout],meta['threshold'])
    adapt=LocalFineTunedWorldModel(base,threshold=meta['threshold'],mode=mode,
                                   seed=seed,lr=.001)
    for g,y in support: adapt.observe(g,y)
    adapt.fit(steps=steps)
    adapted_predictions=neural_bits(adapt.model,[(x,x.bits) for x,_ in heldout],meta['threshold'])
    fields={'queries':len(heldout),'disagreements':0,'base_exact':0,'adapt_exact':0,
            'base_disagree_exact':0,'adapt_disagree_exact':0,
            'symbolic_exact':0,'symbolic_wrong':0,'symbolic_abstained':0}
    for (g,truth),frozen,learned in zip(heldout,base_predictions,adapted_predictions):
        fields['base_exact']+=frozen==truth
        fields['adapt_exact']+=learned==truth
        difference=external_next(g,'toggle')!=truth
        fields['disagreements']+=difference
        if difference:
            fields['base_disagree_exact']+=frozen==truth
            fields['adapt_disagree_exact']+=learned==truth
        candidate,confidence=symbolic_candidate(support,g)
        if candidate is None:
            fields['symbolic_abstained']+=1
        elif candidate==truth:
            fields['symbolic_exact']+=1
        else:
            fields['symbolic_wrong']+=1
    return fields


def run(output='results_v51/benchmark.json', *, worlds=18,support=24,queries=12,
        steps=35,noise=0, first_seed=851000, include_decoder=True, laws=LAWS):
    torch.set_num_threads(1)
    base,meta=load('checkpoints/jepa.pt')
    report={'config':{'worlds_per_law':worlds,'support_transitions_per_world':support,
            'heldout_queries_per_world':queries,'gradient_steps_per_world':steps,
            'noise_per_observed_bit':noise,'first_world_seed':first_seed,
            'laws':list(LAWS),'base_weights':'checkpoints/jepa.pt',
            'heldout_never_used_for_adaptation':True},'laws':{},'total':{}}
    modes=['full','decoder'] if include_decoder else ['full']
    for law_i,law in enumerate(laws):
        results={}
        for mode in modes:
            counts={}
            for i in range(worlds):
                row=measure(base,meta,first_seed+law_i*10000+i,law,
                            support_count=support,query_count=queries,
                            steps=steps,noise=noise,mode=mode)
                for k,v in row.items(): counts[k]=counts.get(k,0)+v
            results[mode]=counts
        report['laws'][law]=results
        print('v5.1 benchmark',law,results,flush=True)
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    Path(output).write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--worlds',type=int,default=18)
    p.add_argument('--support',type=int,default=24)
    p.add_argument('--steps',type=int,default=35)
    p.add_argument('--noise',type=float,default=0)
    p.add_argument('--first-seed',type=int,default=851000)
    p.add_argument('--output',default='results_v51/benchmark.json')
    p.add_argument('--no-decoder',action='store_true')
    p.add_argument('--laws',default='toggle,set,parity,clear')
    a=p.parse_args()
    run(a.output,worlds=a.worlds,support=a.support,steps=a.steps,
        noise=a.noise,first_seed=a.first_seed,include_decoder=not a.no_decoder,
        laws=tuple(a.laws.split(',')))
