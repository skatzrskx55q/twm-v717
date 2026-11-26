"""Disjoint heldout syntax/operator/role tests; independent exact-world teacher."""
import argparse,json
from pathlib import Path
from dataclasses import replace
from .world import make_case,reference_transition,predict,encode,Gate,Atom,leaves,HELDOUT_TABLES,TRAIN_TABLES,Case
from .train import load


def score(m,cases):
    exact=accepted=positive_correct=invalid=0
    for c in cases:
        want=reference_transition(c);got=predict(m,c)
        ok=(want==got);exact+=int(ok)
        accepted+=int(want[1]);positive_correct+=int(ok and want[1])
        invalid+=int(any(x<0 or x>cap for x,cap in zip(got[0].stocks,got[0].capacities)))
    return dict(total=len(cases),exact=exact,nontrivial=accepted,correct_nontrivial=positive_correct,invalid_numeric=invalid)


def suite(seed=97500,n=100):
    return {
        'familiar': [make_case(seed+k,'rooms',6,depth=1,amount=1+k%3) for k in range(n)],
        'unseen_domain_names': [make_case(seed+1000+k,'alien_world_α',6,depth=1,amount=1+k%3) for k in range(n)],
        'unseen_truth_tables': [make_case(seed+2000+k,'factory',6,depth=1,heldout=True) for k in range(n)],
        'unseen_composition_depth3': [make_case(seed+3000+k,'rooms',6,depth=3) for k in range(n)],
        'four_roles_witness': [make_case(seed+4000+k,'warehouse',6,depth=2,witness=True) for k in range(n)],
        'new_truth_tables_and_witness': [make_case(seed+5000+k,'alien_world_β',6,depth=2,witness=True,heldout=True) for k in range(n)],
        'larger_world_10_objects': [make_case(seed+6000+k,'factory',10,depth=1) for k in range(n)],
        'ood_amount_7': [make_case(seed+7000+k,'factory',6,depth=1,amount=7) for k in range(n)],
    }


def contrastive_tables(m,seed,count=60):
    """Eval-only: complementary operator semantics on IDENTICAL world and roles."""
    inspected=correct=changed_predictions=0
    for k in range(count*8):
        c=make_case(seed+k,'alien_counterfactual',6,depth=1,amount=1+k%3)
        body=c.law.expr.right.right
        flipped=Gate(tuple(1.-v for v in body.table),body.left,body.right)
        altered=replace(c,law=replace(c.law,expr=replace(c.law.expr,right=replace(c.law.expr.right,right=flipped))))
        target1=reference_transition(c);target2=reference_transition(altered)
        if target1==target2:continue
        r1=predict(m,c);r2=predict(m,altered)
        inspected+=1;correct+=int(r1==target1 and r2==target2)
        changed_predictions+=int(r1!=r2)
        if inspected==count:break
    return dict(pairs=inspected,both_correct=correct,prediction_changed=changed_predictions)


def witness_counterfactual(m,seed,count=30):
    """Change only one graph fact involving the heldout fourth role."""
    pairs=success=changes=0
    for k in range(count*40):
        c=make_case(seed+k,'new_witness_world',6,depth=2,witness=True,heldout=True)
        role_atoms=[a for a in leaves(c.law.expr) if a.left=='w' or a.right=='w']
        assert role_atoms
        actor=c.actor;es=c.state.entities
        # Unique pair designated only through the source graph, not the model.
        us=[t[2] for t in c.state.facts if t[0]=='new_witness_world:targetU' and t[1]==actor]
        vs=[t[2] for t in c.state.facts if t[0]=='new_witness_world:targetV' and t[1]==actor]
        if len(us)!=1 or len(vs)!=1:continue
        u,v=us[0],vs[0]
        for w in es:
            if w in (u,v):continue
            a=role_atoms[0];roles=dict(actor=actor,u=u,v=v,w=w)
            f=(a.predicate,roles[a.left],roles[a.right])
            facts=set(c.state.facts)
            if f in facts:facts.remove(f)
            else:facts.add(f)
            cc=replace(c,state=replace(c.state,facts=frozenset(facts)))
            if reference_transition(c)==reference_transition(cc):continue
            observed=(predict(m,c),predict(m,cc))
            correct=(reference_transition(c),reference_transition(cc))
            pairs+=1;success+=int(observed==correct);changes+=int(observed[0]!=observed[1])
            break
        if pairs==count:break
    return dict(discriminating_pairs=pairs,both_correct=success,prediction_changed=changes)


def negative_controls(m,seed,count=80):
    """No-op baseline and neural response to deliberately corrupted tables."""
    cases=suite(seed,count)['unseen_truth_tables']; no_op=unmodified=ablated=0
    for c in cases:
        goal=reference_transition(c)
        no_op+=int((c.state,False)==goal)
        unmodified+=int(predict(m,c)==goal)
        b=c.law.expr.right.right
        all_false=Gate((0.,0.,0.,0.),b.left,b.right)
        corrupted=replace(c,law=replace(c.law,expr=replace(c.law.expr,right=replace(c.law.expr.right,right=all_false))))
        ablated+=int(predict(m,corrupted)==goal)
    return dict(total=count,correct_noop=no_op,correct_original=unmodified,correct_corrupt_table=ablated)


def rollout(m,seed,length=45,witness=False,heldout=False):
    # The initial facts are fixed; the generator specifies laws only for every
    # step from an independent seed, never injecting teacher state to the model.
    initial=make_case(seed,'rooms',n=6,depth=1,witness=witness)
    expected=initial.state;actual=expected
    full=True;prefix=exact=nontrivial=invalid=0
    for k in range(length):
        synthetic=make_case(seed*100+k,'rooms',n=6,depth=2 if witness else 1,witness=witness,heldout=heldout,amount=1+k%3)
        action=synthetic.law
        # Replace the fixed selector names with the actual current-world
        # predicate names (they are already shared across synthetic worlds).
        ref=reference_transition(Case(initial.actor,expected,action,'rooms'))
        pred=predict(m,Case(initial.actor,actual,action,'rooms'))
        ok=ref==pred;exact+=int(ok);nontrivial+=int(ref[1]);
        if full and ok:prefix+=1
        else:full=False
        expected=ref[0];actual=pred[0]
        if any(x<0 or x>cap for x,cap in zip(actual.stocks,actual.capacities)):
            # Stop the neural trajectory: no posthoc state repair. The rest of
            # the episode is NOT counted as correct or executed.
            invalid+=1
            break
    return dict(length=length,prefix=prefix,full=prefix==length,exact_steps=exact,nontrivial_actions=nontrivial,invalid_steps=invalid,executed_steps=k+1)


def run(m,seed=97500,n=100,episodes=8):
    out={'seed':seed,'suite':{name:score(m,cases) for name,cases in suite(seed,n).items()}}
    out['counterfactual_tables']=contrastive_tables(m,seed+12000,60)
    out['negative_controls']=negative_controls(m,seed+19000,80)
    out['witness_counterfactual']=witness_counterfactual(m,seed+25000,30)
    out['rollouts']={}
    for kind in ('familiar','witness_heldout'):
        histories=[rollout(m,seed+20000+i,length=45 if kind=='familiar' else 90,witness=(kind!='familiar'),heldout=(kind!='familiar')) for i in range(episodes)]
        out['rollouts'][kind]=dict(episodes=episodes,length=histories[0]['length'],full=sum(q['full'] for q in histories),
                        exact_steps=sum(q['exact_steps'] for q in histories),nontrivial_actions=sum(q['nontrivial_actions'] for q in histories),
                        invalid_steps=sum(q['invalid_steps'] for q in histories),histories=histories)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--seed',type=int,default=97500)
    p.add_argument('--n',type=int,default=100);p.add_argument('--episodes',type=int,default=8);p.add_argument('--out',required=True);a=p.parse_args()
    m=load(a.checkpoint);r=run(m,a.seed,a.n,a.episodes)
    Path(a.out).write_text(json.dumps(r,ensure_ascii=False,indent=2));print(json.dumps({'suite':r['suite'],'rollouts':{k:{z:v for z,v in val.items() if z!='histories'} for k,val in r['rollouts'].items()}},ensure_ascii=False,indent=2))
