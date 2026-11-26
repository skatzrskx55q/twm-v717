"""Out-of-family test: novel verb, multi-effect rule, distractors and optional near-miss.

Only this benchmark uses oracle labels; neural inference never does.
Unlike the training generator, each action may ADD and REMOVE many facts.
"""
import argparse, json, random
from pathlib import Path
from twm.schema import Atom, Rule, World, bind_pattern
from twm.oracle import step as oracle_step
from twm_v2.novel import novel_world


def multi_effect_world(rng, k=5, n_add=4, n_remove=4, distractors=30, valid=True):
    # Generate new predicate names in effects; do not provide 'seen' action names.
    base, action = novel_world(rng, k=k, distractors=distractors, valid=True)
    rule = base.rules[action.name]
    variables = list(rule.params)
    def pat(prefix, i):
        nargs = rng.randint(1, min(len(variables),4))
        return Atom(f'{prefix}_{i}_{rng.getrandbits(48)}',tuple(rng.choice(variables) for _ in range(nargs)))
    adds=tuple(pat('produce',i) for i in range(n_add))
    removes=tuple(pat('consume',i) for i in range(n_remove))
    expanded=Rule(rule.action,rule.params,rule.conditions,adds,removes)
    facts=set(base.facts)
    for pat0 in removes:
        facts.add(bind_pattern(pat0,expanded,action))
    # Exact positive/negative pair: same rule and same action, one required fact removed.
    if not valid and expanded.conditions:
        delete=bind_pattern(rng.choice(expanded.conditions),expanded,action)
        facts.discard(delete)
    return World(dict(base.entities),frozenset(facts),{expanded.action:expanded}),action


def score(model,n=100,seed=77003):
    rng=random.Random(seed)
    results=[]
    for k,adds,rems,distractors in [(1,2,2,16),(3,4,4,30),(8,6,6,60),
                                    (12,8,8,100)]:
        valid_correct=exact=tp=fp=fn=0
        for i in range(n):
            w,action=multi_effect_world(rng,k=k,n_add=adds,n_remove=rems,
                                        distractors=distractors,valid=bool(i%2))
            target,valid=oracle_step(w,action)
            predicted,pv,_=model.predict(w,action)
            valid_correct+=int(valid==pv);exact+=int(predicted.facts==target.facts)
            true_delta=target.facts.symmetric_difference(w.facts)
            pred_delta=predicted.facts.symmetric_difference(w.facts)
            tp+=len(true_delta&pred_delta);fp+=len(pred_delta-true_delta);fn+=len(true_delta-pred_delta)
        precision=tp/max(1,tp+fp);recall=tp/max(1,tp+fn)
        results.append({'conditions':k,'additions':adds,'removals':rems,
                        'distractors':distractors,'n':n,
                        'validity_accuracy':valid_correct/n,'exact_state_accuracy':exact/n,
                        'edit_precision':precision,'edit_recall':recall})
    return {'seed':seed,'results':results,'note':'Held-out grammar with 2..8 effects of each kind. Effects still must be specified in rules.'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',default='checkpoints/twm_v2_hardneg_only.pt')
    p.add_argument('--n',type=int,default=100)
    p.add_argument('--json',default='results_v22/multi_effect.json')
    a=p.parse_args()
    from twm_v2.train import load
    m=load(a.checkpoint)
    import torch
    torch.set_num_threads(min(2,torch.get_num_threads()))
    result=score(m,a.n)
    Path(a.json).write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
