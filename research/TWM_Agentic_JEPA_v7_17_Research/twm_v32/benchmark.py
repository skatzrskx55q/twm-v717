"""Independent held-out test, transparent baselines and nonidentifiability test.

This module is EVALUATION-ONLY; no inference module imports it.
"""
from __future__ import annotations
import argparse,json,time,random
from pathlib import Path
import torch
from .data import make_cases,make_trial
from .gate import evidence_features,MERGE,RULE_ONLY,ABSTAIN,ACTIONS
from .model import load
from twm_v31.hybrid import load as load_v31

KINDS=('matched','stable','foreign','without_tag','mixed_sources','no_control')


def simple_heuristic(c):
    """Strong hand-built baseline on exactly the same public observable features.

    This reveals how much easier the synthetic regime-marked task is than
    discovering genuinely new causal laws.
    """
    f=evidence_features(c.world,c.action,c.observations)
    if f[5]<.5 or f[6]<.5 or f[1]<.49:return ABSTAIN
    if f[13]<.5:return RULE_ONLY
    return MERGE


def evaluate(seed=32555,n_each=50,depths=(3,5,9),difficulty='paired',
             save=None,do_legacy=False):
    torch.set_num_threads(1);t0=time.perf_counter()
    cases=make_cases(seed,n_each,depths=depths,difficulty=difficulty)
    engine=load();legacy=load_v31(selector_variant='v28') if do_legacy else None
    counts={k:dict(n=0,gate_correct=0,baseline_correct=0,
                   complete_states=0,wrong_commits=0,abstentions=0,
                   legacy_partial_exact=0,legacy_complete_exact=0)
            for k in KINDS}
    for c in cases:
        s=counts[c.source_kind];s['n']+=1
        idx,_,_=engine.gate.decide(c.world,c.action,c.observations,engine.min_confidence)
        s['gate_correct']+=int(idx==c.label)
        s['baseline_correct']+=int(simple_heuristic(c)==c.label)
        got=engine.predict(c.world,c.action,c.observations)
        s['abstentions']+=int(got.status=='insufficient_evidence')
        s['wrong_commits']+=int(c.label==ABSTAIN and got.state.facts!=c.world.facts)
        if c.truth is not None:
            s['complete_states']+=int(got.state.facts==c.truth.facts and got.status in ('complete','rule_only_provisional'))
            if legacy is not None:
                # Legacy mode is explicitly supplied by benchmark; the new
                # learned gate gets NO mode input.
                predp=legacy.predict(c.world,c.action,c.observations,'partial')
                predc=legacy.predict(c.world,c.action,c.observations,'complete')
                s['legacy_partial_exact']+=int(predp.state.facts==c.truth.facts)
                s['legacy_complete_exact']+=int(predc.state.facts==c.truth.facts)
    out={'seed':seed,'difficulty':difficulty,'depths':depths,'n_each':n_each,
         'elapsed_seconds':round(time.perf_counter()-t0,2),'by_kind':counts,
         'notes':['World context markers are PUBLIC synthetic facts; regime compatibility is visible by exact predicate equality.',
                  'Unsupported/mismatched contexts are evaluated by abstention, NOT by pretending to know the hidden next state.',
                  'Simple fixed matching heuristic uses exactly the same features and can match the learned router.',
                  'No hidden rule completeness variable is inferred.']}
    if save:
        p=Path(save);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    return out


def ambiguity(seed=32771,n=30,save=None):
    """Formal identifiability challenge: EXACT same input, two possible laws.

    The extra effect may actually happen or not happen under the same fully
    observable inputs if completeness is latent. No predictor can always
    discriminate these counterfactual target worlds.
    """
    rng=random.Random(seed);model=load();rows=[]
    for _ in range(n):
        c=make_trial(rng,'matched',depth=rng.choice((3,5,9)))
        k,probs,_=model.gate.decide(c.world,c.action,c.observations)
        # Two alternative stipulated laws have identical visible inputs:
        # Law 1: the remote effect transfers. Law 2: it does not.
        # Law 2 is represented by the explicit-only effect truth.
        p=model.predict(c.world,c.action,c.observations)
        remote_truth=c.truth.facts
        explicit_only=model.previous.rule_model
        from twm_v30.model import predict as rule_predict
        local_truth=rule_predict(explicit_only,c.world,c.action).state.facts
        rows.append({'same_observations_and_rules':True,
                     'targets_distinct':local_truth!=remote_truth,
                     'prediction_matches_remote':p.state.facts==remote_truth,
                     'prediction_matches_local':p.state.facts==local_truth,
                     'gate_action':ACTIONS[k]})
    out={'n':len(rows),'all_truths_distinct':all(x['targets_distinct'] for x in rows),
         'matches_remote':sum(x['prediction_matches_remote'] for x in rows),
         'matches_local':sum(x['prediction_matches_local'] for x in rows),
         'undecidable_without_additional_domain_or_completeness_information':True,
         'explanation':'For each identical public input, there are two compatible latent causal laws with different consequences. This is an identifiability warning, not a valid per-world accuracy estimate.'}
    if save:
        p=Path(save);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=32555)
    p.add_argument('--each',type=int,default=50)
    p.add_argument('--difficulty',default='paired',choices=('paired','imperfect','unpaired'))
    p.add_argument('--compare-legacy',action='store_true')
    p.add_argument('--save',default='results_v32/benchmark.json')
    a=p.parse_args()
    out=evaluate(a.seed,a.each,difficulty=a.difficulty,
                 save=a.save,do_legacy=a.compare_legacy)
    print(json.dumps(out,ensure_ascii=False,indent=2))
