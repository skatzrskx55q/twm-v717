"""Independent harder tests. The oracle is used to LABEL tests, never inference."""
import argparse, json, random
from pathlib import Path
from twm.schema import Atom, World, bind_pattern
from twm.oracle import step as oracle_step
from .novel import novel_world
from .train import load
from .evaluate import rollout


def near_miss_pair(rng, k, distractors):
    assert k >= 1
    pos, action = novel_world(rng,k=k,distractors=distractors,valid=True)
    rule=pos.rules[action.name]
    atom=bind_pattern(rng.choice(rule.conditions),rule,action)
    facts=set(pos.facts)
    facts.remove(atom)
    args=list(atom.args)
    new_id=rng.choice([i for i in pos.entities if i not in args])
    args[rng.randrange(len(args))]=new_id
    facts.add(Atom(atom.pred,tuple(args)))
    neg=World(dict(pos.entities),frozenset(facts),dict(pos.rules))
    pos_next,p_ok=oracle_step(pos,action)
    neg_next,n_ok=oracle_step(neg,action)
    assert p_ok and not n_ok
    return pos,neg,action,pos_next,neg_next


def run(model,n=100,seed=20261022):
    cases=[]
    for k,d in [(1,18),(3,30),(6,80),(12,100),(20,120)]:
        rng=random.Random(seed + k*1009+d)
        right=exact=pos_ok=neg_ok=0
        gaps=[]
        for _ in range(n):
            pos,neg,action,tp,tn=near_miss_pair(rng,k,d)
            pp,pv,p_prob=model.predict(pos,action)
            np,nv,n_prob=model.predict(neg,action)
            right+=int(pv and not nv)
            exact+=int(pp.facts==tp.facts and np.facts==tn.facts)
            pos_ok+=int(pv); neg_ok+=int(not nv)
            gaps.append(p_prob-n_prob)
        cases.append(dict(conditions=k,distractors=d,n=n,
                          both_validities_correct=right/n,
                          exact_both_states=exact/n,
                          positive_recall=pos_ok/n,negative_recall=neg_ok/n,
                          probability_gap=sum(gaps)/n))
    long=[rollout(model,'new',length,length_n) for length,length_n in ((16,max(12,n//8)),(32,max(12,n//8)))]
    return dict(seed=seed,scenarios=cases,long_rollouts=long,
                note='Synthetic rule grammar only, not arbitrary world understanding')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',default='checkpoints/twm_v2.pt')
    p.add_argument('--n',type=int,default=100)
    p.add_argument('--seed',type=int,default=20261022)
    p.add_argument('--json',default='results_local/stress.json')
    a=p.parse_args()
    result=run(load(a.checkpoint),a.n,a.seed)
    dest=Path(a.json);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
