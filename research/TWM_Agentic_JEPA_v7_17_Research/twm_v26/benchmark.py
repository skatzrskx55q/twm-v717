"""Honest held-out multi-action *neural autonomous* evaluation.

Only benchmark/teacher-forced diagnostic accesses truth trajectories. The
predictors never receive ground-truth intermediate states in closed-loop mode.
Reports terminal exactness, all-prefix exactness, per-step validity, and
uncertainty separately. Results are within one synthetic generator grammar.
"""
from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
import torch
from twm.schema import World
from .sparse import load
from twm_v25.baselines import symbolically_transfer_with_neural_legality
from .data import make_episode
from .rollout import AutonomousRollout


class SymbolicComparator:
    """Evaluation-only *hand-coded* path enumerator + same NEURAL legality.

    DO NOT use this module as the TWM neural predictor. It is exclusively a
    competitive nonneural control to reveal whether learning is necessary.
    """
    def __init__(self,model):self.model=model
    def predict_audited(self,demo,target,action):
        result,di=symbolically_transfer_with_neural_legality(
            demo,target,action,self.model,max_depth=10)
        ok=di['status']!='invalid_action'
        return result,ok,di['probability'],{
            'status':di['status'],'applied_edits':di['applied_edits'] if ok else 0,
            'abstained_edits':[None]*di['abstained_edits'],
            'reasoning_steps':0}


def strip_model_prev_world_teacher_forced(model,episode):
    """DIAGNOSTIC ONLY, not an autonomous rollout: true state per step."""
    preds=[]; statuses=[];valids=[]
    for j,req in enumerate(episode.requests):
        prev=episode.truths[j-1].copy() if j else episode.initial.copy()
        if req.rule_update is not None:
            prev.rules[req.action.name]=req.rule_update
        world,v,_,audit=model.predict_audited(req.demonstration,prev,req.action)
        preds.append(world);statuses.append(audit['status']);valids.append(v)
    return preds,statuses,valids


def eval_family(model,baseline,n,seed,length,hop_range=(1,4),switched=False,
                distractors=1,kind='linked',condition_mode='original'):
    rng=random.Random(seed);rows=[]
    tracker={k:0 for k in ['neural_exact_final','symbolic_exact_final',
            'neural_exact_all_prefixes','symbolic_exact_all_prefixes',
            'neural_prefix_steps_exact','symbolic_prefix_steps_exact',
            'neural_valid_correct','symbolic_valid_correct',
            'teacher_forced_step_exact','teacher_forced_valid_correct',
            'neural_complete_runs','neural_ambiguous_runs','neural_abstained_edits',
            'symbolic_ambiguous_runs','noop_exact_final','required_trigger_steps']}
    steps_all=0;latency=[]
    for k in range(n):
        episode=make_episode(rng,length=length,hop_range=hop_range,switched=switched,
                             distractors=distractors,kind=kind,condition_mode=condition_mode)
        t0=time.perf_counter()
        trace=AutonomousRollout(model).run(episode.initial,episode.requests,
                                            on_ambiguity='continue')
        latency.append(time.perf_counter()-t0)
        symtrace=(AutonomousRollout(baseline).run(episode.initial,episode.requests,
                                            on_ambiguity='continue') if baseline is not None else None)
        one_step_preds,teacher_stat,teacher_val=strip_model_prev_world_teacher_forced(model,episode)
        neural_prefix=[s.state.facts==truth.facts for s,truth in zip(trace.steps,episode.truths)]
        symbolic_prefix=([s.state.facts==truth.facts for s,truth in zip(symtrace.steps,episode.truths)]
                        if symtrace is not None else [])
        teacher_correct=[pred.facts==truth.facts for pred,truth in zip(one_step_preds,episode.truths)]
        tracker['neural_exact_final']+=int(neural_prefix[-1])
        tracker['symbolic_exact_final']+=int(symbolic_prefix[-1]) if symbolic_prefix else 0
        tracker['neural_exact_all_prefixes']+=int(all(neural_prefix))
        tracker['symbolic_exact_all_prefixes']+=int(all(symbolic_prefix)) if symbolic_prefix else 0
        tracker['neural_prefix_steps_exact']+=sum(neural_prefix)
        tracker['symbolic_prefix_steps_exact']+=sum(symbolic_prefix)
        tracker['teacher_forced_step_exact']+=sum(teacher_correct)
        tracker['neural_valid_correct']+=sum(s.valid==v for s,v in zip(trace.steps,episode.validity))
        tracker['symbolic_valid_correct']+=(sum(s.valid==v for s,v in zip(symtrace.steps,episode.validity))
                                           if symtrace is not None else 0)
        tracker['teacher_forced_valid_correct']+=sum(v==gt for v,gt in zip(teacher_val,episode.validity))
        tracker['neural_complete_runs']+=int(trace.status=='complete')
        tracker['neural_ambiguous_runs']+=int(any(s.status=='partial_ambiguous' for s in trace.steps))
        tracker['symbolic_ambiguous_runs']+=(int(any(s.status=='partial_ambiguous' for s in symtrace.steps))
                                            if symtrace is not None else 0)
        tracker['neural_abstained_edits']+=sum(s.abstained_edits for s in trace.steps)
        tracker['noop_exact_final']+=int(episode.initial.facts==episode.truths[-1].facts)
        tracker['required_trigger_steps']+=sum(episode.validity) if kind=='linked' else 0
        steps_all+=len(episode.requests)
    return {'n_episodes':n,'length_actions':length,'steps_per_episode':len(episode.requests),
            'total_step_predictions':steps_all,'hop_range':hop_range,'distractors':distractors,
            'kind':episode.kind,'seed':seed,'symbolic_evaluated':baseline is not None,'counts':tracker,
            'rates':{k:(None if baseline is None and k.startswith('symbolic_') else
                       round(v/(steps_all if k in ('neural_prefix_steps_exact','symbolic_prefix_steps_exact',
                    'neural_valid_correct','symbolic_valid_correct','teacher_forced_step_exact',
                    'teacher_forced_valid_correct') else n),4))
                     for k,v in tracker.items() if k not in ('neural_abstained_edits','required_trigger_steps')},
            'median_runtime_s_per_rollout':round(sorted(latency)[len(latency)//2],4)}


def evaluate(n=15,seed=26011,checkpoint='checkpoints/twm_v25_anytime.pt',
             out='results_v26/benchmark.json',quick=False):
    torch.set_num_threads(min(2,torch.get_num_threads()));model=load(checkpoint)
    symbolic=None;start=time.perf_counter()
    configs=[(4,(1,4),False,1,'linked','original'),
             (6,(1,4),False,2,'linked','original'),
             (6,(1,4),True,2,'linked','original'),
             (8,(5,8),False,2,'linked','original'),
             (6,(1,4),False,2,'independent','original'),
             (6,(1,4),False,2,'linked','conjunction_present'),
             (6,(1,4),False,2,'linked','conjunction_missing')]
    if quick:configs=configs[:2]
    families=[]
    for i,(length,hop,switched,dis,kind,condmode) in enumerate(configs):
        result=eval_family(model,symbolic,n,seed+i*11003,length,hop,switched,dis,kind,condmode)
        families.append(result)
        print(result['kind'],'L',length,'hop',hop,
              'neural final',result['rates']['neural_exact_final'],
              'all prefixes',result['rates']['neural_exact_all_prefixes'],
              'teacher_forced step',result['rates']['teacher_forced_step_exact'],
              'symbolic','not run (separate control)',flush=True)
    output={'version':'v2.6_rollout_audit','seed':seed,'n_per_family':n,'families':families,
            'elapsed_s':round(time.perf_counter()-start,1),
            'training':'NO new v2.6 weights trained; frozen v2.5 checkpoint reused',
            'benchmark_design':[
                'Models receive initial state and support demonstration for each action; no truth states fed during autonomous inference.',
                'Teacher-forced metric explicitly DOES supply truth previous state for diagnosis, and must not be described as autonomous.',
                'Causal dependencies: each action adds the next action precondition; no-op cannot solve these.',
                'Public rule switches are explicitly externally supplied, not inferred by a neural law model.',
                'New labels and entity IDs per episode; generator grammar shared with v2.5.',
                'Symbolic comparator is an evaluation-only handwritten graph-matching algorithm and is not used by neural rollout.',
                'All metric counts on synthetic formal worlds; not evidence of physical-world reasoning.'
            ]}
    file=Path(out);file.parent.mkdir(exist_ok=True,parents=True)
    file.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf8')
    return output


def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=15)
    p.add_argument('--seed',type=int,default=26011)
    p.add_argument('--checkpoint',default='checkpoints/twm_v25_anytime.pt')
    p.add_argument('--out',default='results_v26/benchmark.json')
    p.add_argument('--quick',action='store_true')
    a=p.parse_args();evaluate(**vars(a))
if __name__=='__main__':main()
