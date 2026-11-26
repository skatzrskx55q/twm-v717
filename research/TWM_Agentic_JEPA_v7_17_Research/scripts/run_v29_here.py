"""TWM v2.9 CPU-first local runner (no Colab)."""
import argparse,json,random,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from twm_v29.predictor import load
from twm_v29.ood_data import make_structural_trial
from twm_v29.benchmark import benchmark

p=argparse.ArgumentParser()
p.add_argument('--test',action='store_true')
p.add_argument('--benchmark',action='store_true')
p.add_argument('--train',action='store_true')
p.add_argument('--n',type=int,default=20)
p.add_argument('--seed',type=int,default=29501)
p.add_argument('--out',default='results_v29/local_benchmark.json')
a=p.parse_args()
if a.test:
    raise SystemExit(subprocess.call([sys.executable,'-m','pytest','-q','tests']))
if a.train:
    from twm_v29.train import train
    print(json.dumps(train(),ensure_ascii=False,indent=2));raise SystemExit()
if a.benchmark:
    result=benchmark(seed=a.seed,n=a.n)
    q=Path(a.out);q.parent.mkdir(parents=True,exist_ok=True)
    q.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'saved':str(q),'seconds':result['seconds'],
                     'rows':[{k:r[k] for k in ('family','n','correct')} for r in result['rows']]},
                     indent=2,ensure_ascii=False));raise SystemExit()
model=load()
for grammar in ('quaternary','role_scrambled'):
    t=make_structural_trial(random.Random(29122),grammar=grammar,hops=7)
    state,valid,meta=model.predict_audited(t.observations,t.target,t.target_action)
    print(grammar,json.dumps({'status':meta['status'],'valid':valid,
             'added_facts':len(state.facts-t.target.facts),
             'removed_facts':len(t.target.facts-state.facts),
             'exact_if_grounded':state.facts==t.truth.facts if grammar=='quaternary' else None},
             ensure_ascii=False))
