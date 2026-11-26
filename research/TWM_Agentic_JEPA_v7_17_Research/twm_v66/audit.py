"""Fresh locked heldout audit. Oracle imported only for evaluation labels."""
from pathlib import Path
import argparse,json,time
import torch
from twm_v63.evaluate import load,rollout,score,exact_world
from twm_v63.train import make_cases
from twm_v63.inference import predict
from twm_v63.world import PREDICATES
from twm_v65.scenarios import contrastive_cases
from .train import boundary_cases
from .ensemble import load_ensemble

SEEDS={'ordinary':1990101,'larger':1990201,'amount6':1990301,
       'boundary':1990401,'four_laws':1990501,'rollout45':1991001,'rollout90':1992001}

def audit(paths,quick=False,out='results_v66/heldout_audit.json'):
    torch.set_num_threads(1)
    t0=time.perf_counter()
    cases={
     'ordinary':make_cases(SEEDS['ordinary'],150 if quick else 260,5,13),
     'larger':make_cases(SEEDS['larger'],60 if quick else 140,16,30),
     'amount6':make_cases(SEEDS['amount6'],60 if quick else 140,5,13,6,6),
     'boundary':boundary_cases(SEEDS['boundary'],80 if quick else 160)[0],
    }
    pairs=contrastive_cases(SEEDS['four_laws'],35 if quick else 75)
    roll45=6 if quick else 20;roll90=6 if quick else 15
    result={'audit_seeds':SEEDS,'all_models_same_cases':True,'teacher_only_evaluation':True,
            'no_oracle_state_injection':True,'no_runtime_repair':True,'results':{}}
    for p in paths:
        model=load_ensemble(p.split('++')) if '++' in p else load(p)
        outputs={key:score(model,cs) for key,cs in cases.items()}
        passed=0
        for group in range(0,len(pairs),4):
            passed+=int(all(exact_world(predict(model,w,a,l),t) for w,a,l,t,_ in pairs[group:group+4]))
        r45=[rollout(model,seed=SEEDS['rollout45']+i,length=45) for i in range(roll45)]
        r90=[rollout(model,seed=SEEDS['rollout90']+i,length=90) for i in range(roll90)]
        def tally(rs,length):
            return {'full':sum(r['steps_run']==length and r['exact_steps']==length for r in rs),
                    'count':len(rs),'exact_steps':sum(r['exact_steps'] for r in rs),
                    'invalid':sum(r['halted_at_step'] is not None for r in rs),
                    'first_error_steps':[r['first_incorrect_step'] for r in rs],
                    'episodes':rs}
        key='ensemble_'+ '_'.join(Path(x).stem for x in p.split('++')) if '++' in p else Path(p).stem
        result['results'][key]={'datasets':outputs,'four_law_full':passed,'four_law_total':len(pairs)//4,
                                'rollout45':tally(r45,45),'rollout90':tally(r90,90)}
        print(key,'scores',[(x,v['full_exact'],v['total']) for x,v in outputs.items()],
              'cf',passed,'/',len(pairs)//4,'45',tally(r45,45)['full'],'/',roll45,
              '90',tally(r90,90)['full'],'/',roll90,
              '90steps',sum(r['exact_steps'] for r in r90),'90invalid',tally(r90,90)['invalid'],flush=True)
        Path(out).parent.mkdir(parents=True,exist_ok=True)
        Path(out).write_text(json.dumps(result,indent=2,ensure_ascii=False))
    result['elapsed_seconds']=round(time.perf_counter()-t0,2)
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    Path(out).write_text(json.dumps(result,indent=2,ensure_ascii=False))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');p.add_argument('--quick',action='store_true');p.add_argument('--out',default='results_v66/heldout_audit.json');a=p.parse_args()
    audit(a.paths,a.quick,a.out)
