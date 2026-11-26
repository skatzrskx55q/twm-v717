"""Post-hoc diagnostic ablations on already-audited seeds, not a heldout model-selection benchmark."""
import copy,json
from pathlib import Path
import torch
from twm_v63.train import make_cases
from twm_v66.train import boundary_cases
from .evaluate import load,score,rollout
from .inference import predict

def zero_last(layer):
    with torch.no_grad():
        layer.weight.zero_();layer.bias.zero_()

def main():
    torch.set_num_threads(1)
    seeds45=list(range(2671001,2671013))
    seeds90=list(range(2672001,2672009))
    ordinary=make_cases(2670001,160,5,12)
    boundary=boundary_cases(2670601,100)[0]
    output={}
    for seed in (671,672):
        baseline=load(f'checkpoints_v67/coupled_seed{seed}.pt')
        for mode in ('all','disable_edge','disable_sign','disable_event'):
            m=copy.deepcopy(baseline)
            if mode=='disable_edge':zero_last(m.edge_delta[-1])
            if mode=='disable_sign':zero_last(m.sign_delta[-1])
            if mode=='disable_event':zero_last(m.event_delta)
            a=score(m,ordinary,predict);b=score(m,boundary,predict)
            r45=[rollout(m,predict,x,45) for x in seeds45]
            r90=[rollout(m,predict,x,90) for x in seeds90]
            key=f'seed{seed}_{mode}'
            output[key]={'ordinary':a['exact'],'boundary':b['exact'],
                         'full45':sum(r['full'] for r in r45),
                         'exact45':sum(r['exact_steps'] for r in r45),
                         'full90':sum(r['full'] for r in r90),
                         'exact90':sum(r['exact_steps'] for r in r90)}
            print(key,output[key],flush=True)
    Path('results_v67/ablation_diagnostics.json').write_text(json.dumps(output,indent=2))
    return output

if __name__=='__main__':main()
