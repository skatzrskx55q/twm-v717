"""Additional adaptive-count experiment; does not replace fixed-budget audit."""
import json
from pathlib import Path
import torch
from twm_v56.pair_scenarios import key_door_world
from twm_v56.pair_teacher import reference_next_pair
from .evaluate import load_models,FAMILIES
from .train import extra_distractors
from .sparse_inference import predict_sparse


def run(count=30):
    torch.set_num_threads(1)
    report={'mode':'adaptive','score_threshold':0.0,'max_per_role':16,
            'training_checkpoint_inherited_from_v56':True,'runs':{}}
    for seed in (60,61,62):
        model,retriever=load_models(seed)
        result={}
        for i,(name,gen) in enumerate(FAMILIES.items()):
            ok=0;proposed=[];failed=[]
            for n in range(count):
                w,a=gen(114_000_000+i*1000+n)
                p,meta=predict_sparse(model,retriever,w,a,adaptive=True)
                valid=reference_next_pair(w,a)
                ok+=p.facts==valid.facts
                proposed.append(meta['proposed_bindings'])
                if p.facts!=valid.facts:failed.append(n)
            result[name]={'exact':ok,'total':count,
                          'mean_bindings':sum(proposed)/len(proposed),'failure_offsets':failed}
        for dense in (False,True):
            ok=0;proposed=[];failed=[]
            for n in range(count):
                w,a=key_door_world(115_000_000+n,keys=12,doors=12) if dense else key_door_world(115_000_000+n)
                if not dense:w=extra_distractors(w,115_000_000+n,80)
                p,meta=predict_sparse(model,retriever,w,a,adaptive=True)
                valid=reference_next_pair(w,a)
                ok+=p.facts==valid.facts
                proposed.append(meta['proposed_bindings'])
                if p.facts!=valid.facts:failed.append(n)
            result['crowded_25' if dense else 'sparse_87']={
                    'exact':ok,'total':count,'mean_bindings':sum(proposed)/len(proposed),
                    'failure_offsets':failed}
        report['runs'][str(seed)]=result
        print('adaptive seed',seed,{k:(v['exact'],v['mean_bindings']) for k,v in result.items()},flush=True)
    Path('results_v57/adaptive_audit.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':run()
