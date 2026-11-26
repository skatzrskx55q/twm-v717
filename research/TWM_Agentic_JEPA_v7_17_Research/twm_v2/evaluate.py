"""Disjoint-seed evaluation; paired rule-switch and autonomous multi-step rollouts.

A score on this narrow grammar is not proof of general world understanding.
"""
import argparse,json,hashlib,random
from pathlib import Path
from .data import paired_worlds, sample_example, episode
from .train import load
from .novel import novel_score
from twm.oracle import step as oracle_step

SEEDS={'train':192,'swap':2919,'new':59331}


def fingerprint(world,action):
    """Record actual data identity, with entity IDs included for audit only."""
    txt=repr((sorted(world.entities.items()), sorted(world.facts),
              sorted(world.rules.items()), action))
    return hashlib.sha256(txt.encode()).hexdigest()


def one_step(model,split,n=60):
    rng=random.Random(SEEDS[split]);correct=exact=noop=reject=frames=tp=preds=truths=0
    ids=[]; action_counts={}; label_counts={'valid':0,'invalid':0}
    for _ in range(n):
        world,action,target,ok=sample_example(rng,split)
        ids.append(fingerprint(world,action));action_counts[action.name]=action_counts.get(action.name,0)+1
        label_counts['valid' if ok else 'invalid']+=1
        result,valid,prob=model.predict(world,action)
        correct+=int(valid==ok);exact+=int(result.facts==target.facts)
        noop+=int(world.facts==target.facts);reject+=int(not ok)
        actual=world.facts.symmetric_difference(target.facts)
        forecast=world.facts.symmetric_difference(result.facts)
        frames+=len(forecast-actual);tp+=len(forecast&actual)
        preds+=len(forecast);truths+=len(actual)
    p=tp/max(1,preds);r=tp/max(1,truths)
    return dict(split=split,examples=n,valid_acc=correct/n,exact_state_acc=exact/n,
                noop_exact_state_acc=noop/n,always_reject_valid_acc=reject/n,
                edit_precision=p,edit_recall=r,edit_f1=(2*p*r/(p+r) if p+r else 0),
                frame_errors_per_step=frames/n,action_counts=action_counts,
                label_counts=label_counts,example_fingerprints=ids)


def paired_counterfactual(model,split,n=40):
    rng=random.Random(SEEDS[split]+10000)
    both=flip=exact_both=0;gaps=[];pplus=[];pminus=[]
    for _ in range(n):
        pos,neg,action,tpos,tneg=paired_worlds(rng,split)
        a,ok_a,prob_a=model.predict(pos,action)
        b,ok_b,prob_b=model.predict(neg,action)
        both+=int(ok_a and not ok_b)
        flip+=int(ok_a!=ok_b)
        exact_both+=int(a.facts==tpos.facts and b.facts==tneg.facts)
        gaps.append(prob_a-prob_b);pplus.append(prob_a);pminus.append(prob_b)
    return dict(split=split,pairs=n,both_validity_correct=both/n,flip_rate=flip/n,
                paired_exact_states=exact_both/n,mean_probability_gap=sum(gaps)/n,
                mean_positive_probability=sum(pplus)/n,mean_negative_probability=sum(pminus)/n)


def rollout(model,split,length,n=12):
    rng=random.Random(SEEDS[split]+length+333333)
    exact_steps=final=invalid=0
    for _ in range(n):
        world,actions=episode(rng,split,length)
        true,pred=world,world.copy()
        for action in actions:
            true,ok=oracle_step(true,action)
            pred,pok,_=model.predict(pred,action)
            invalid+=int(not pok)
            exact_steps+=int(true.facts==pred.facts)
        final+=int(true.facts==pred.facts)
    return dict(split=split,length=length,episodes=n,
                exact_steps_fraction=exact_steps/(n*length),
                exact_final_state_fraction=final/n,
                predicted_invalid_fraction=invalid/(n*length))


def run_all(model,n=60,pairs=40,episodes=12):
    one=[one_step(model,s,n) for s in ('train','swap','new')]
    hashes={s:set(r['example_fingerprints']) for r,s in zip(one,('train','swap','new'))}
    overlaps={a+'_'+b:len(hashes[a]&hashes[b]) for a,b in
              [('train','swap'),('train','new'),('swap','new')]}
    for r in one:r.pop('example_fingerprints')
    result=dict(version='v2',one_step=one,pairs=[paired_counterfactual(model,s,pairs)
                    for s in ('train','swap','new')],
                rollouts=[rollout(model,s,k,episodes) for s in ('train','swap','new')
                          for k in (1,2,4,8)],sample_overlap=overlaps,
                novel_schema=[novel_score(model,n=max(20,n),k=k,distractors=d)
                              for k,d in ((1,18),(3,18),(6,24),(0,18))],
                dataset_seeds=SEEDS,checkpoint_note='Benchmark scores depend on the supplied model checkpoint')
    print(json.dumps(result,indent=2,ensure_ascii=False));return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',default='checkpoints/twm_v2.pt')
    ap.add_argument('--n',type=int,default=60)
    ap.add_argument('--pairs',type=int,default=40)
    ap.add_argument('--episodes',type=int,default=12)
    ap.add_argument('--json',default='results_v2/eval_v2.json')
    args=ap.parse_args();model=load(args.checkpoint)
    data=run_all(model,n=args.n,pairs=args.pairs,episodes=args.episodes)
    path=Path(args.json);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
if __name__=='__main__':main()
