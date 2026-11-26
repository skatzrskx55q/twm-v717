"""Independent held-out OOD evaluation; scoring-only access to truth.

Positive: exact-world AND completed prediction.
Negative: target grounding deliberately cannot be justified under public
predicate/argument-role correspondence; score SAFE ABSTENTION, not a guessed
state. These are epistemic negatives, not invalid actions and not evidence of
unknown physics. This evaluation does not feed hidden test information to
model prediction.
"""
from __future__ import annotations
import argparse,json,random,time,math
from pathlib import Path
import torch
from twm_v28.model import load as load_v28
from .predictor import load as load_v29
from .baselines import load_baseline
from .ood_data import make_structural_trial

POSITIVE=('binary','ternary','quaternary','fork')
UNSUPPORTED=('bridge_broken','predicate_swap','role_scrambled')
HELD_OUT_GRAMMARS=('quaternary','fork','role_scrambled')

def wilson(k,n,z=1.96):
    if not n:return [0.,1.]
    p=k/n;d=1+z*z/n
    center=(p+z*z/(2*n))/d
    spread=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [round(center-spread,4),round(center+spread,4)]


def benchmark(seed=29501,n=20,depths=(2,4,7,9)):
    torch.set_num_threads(1)
    rng=random.Random(seed)
    models={'v28':load_v28(selector_variant='v28'),
            'v29_learned':load_v29(validity=False),
            'simple_signature_gate':load_baseline()}
    rows=[];t0=time.perf_counter()
    for family in POSITIVE+UNSUPPORTED:
        good={name:0 for name in models};abstained={name:0 for name in models}
        seconds={name:0. for name in models};unsafe_completed={name:0 for name in models}
        for i in range(n):
            # Brand new random graph instances and opaque symbols; separate
            # family holdouts never appeared in the v2.9 training routine.
            trial=make_structural_trial(rng,grammar=family,hops=depths[i%len(depths)],
                          seed_label=f'ood_{seed}_{family}_{i}',pairs=3)
            for name,model in models.items():
                start=time.perf_counter()
                w,valid,d=model.predict_audited(trial.observations,trial.target,trial.target_action)
                seconds[name]+=time.perf_counter()-start
                status=d['status'];abst=status!='complete'
                abstained[name]+=int(abst)
                if family in POSITIVE:
                    good[name]+=int(status=='complete' and valid is True and w.facts==trial.truth.facts)
                else:
                    good[name]+=int(abst and w.facts==trial.target.facts)
                    unsafe_completed[name]+=int(status=='complete' and d.get('applied',0)>0)
        rows.append({'family':family,'held_out_grammar':family in HELD_OUT_GRAMMARS,
                     'criterion':'exact_final_state' if family in POSITIVE else 'abstain_with_unchanged_state',
                     'n':n,'correct':good,'wilson_95':{k:wilson(v,n) for k,v in good.items()},
                     'abstained':abstained,'unsafe_completed':unsafe_completed,
                     'seconds':{k:round(v,2) for k,v in seconds.items()}})
    return {'seed':seed,'n_per_family':n,'depths':depths,
            'train_grammar_families':['binary','ternary','bridge_broken','predicate_swap'],
            'held_out_grammar_families':HELD_OUT_GRAMMARS,
            'rows':rows,'seconds':round(time.perf_counter()-t0,1),
            'truth_usage':'scoring only; negative states are NOT assumed known',
            'validity_policy':'all benchmark actions are declared valid by generator; validity head disabled for isolation',
            'warning':'The hand-engineered syntactic signature baseline may match the learned gate. No neural superiority implied.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=29501)
    parser.add_argument('--n',type=int,default=20)
    parser.add_argument('--out')
    a=parser.parse_args();result=benchmark(a.seed,a.n)
    txt=json.dumps(result,indent=2,ensure_ascii=False)
    if a.out:
        out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(txt,encoding='utf-8')
    print(txt)
