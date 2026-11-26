"""v3.0 assertions on counterfactual rules, OOD and no oracle inference."""
import ast,inspect
import pytest,torch
from twm.schema import World,Rule,Action,Atom
from twm_v30.data import make_pair
from twm_v30.model import load,predict,example_features,collate

@pytest.fixture(scope='module')
def model():
    torch.set_num_threads(1)
    return load()

@pytest.mark.parametrize('kind',['condition_swap','effect_swap','deletion_swap'])
@pytest.mark.parametrize('count',[1,3,5,8])
def test_counterfactual_rules_same_world_different_outcome(model,kind,count):
    a,b=make_pair(700100+count,group=0,split='eval',kind=kind,condition_count=count)
    assert a.world.facts==b.world.facts and a.action==b.action
    assert a.world.rules!=b.world.rules
    assert (a.truth.facts,a.valid)!=(b.truth.facts,b.valid)
    for trial in (a,b):
        got=predict(model,trial.world,trial.action)
        assert got.valid==trial.valid
        assert got.state.facts==trial.truth.facts


def _rename(world,action):
    names=list(world.entities)
    mapping={e:'new_entity_'+str(i*11+3) for i,e in enumerate(reversed(names))}
    prednames={a.pred for a in world.facts}
    rule=world.rules[action.name]
    prednames|={a.pred for a in rule.conditions+rule.additions+rule.removals}
    preds={p:'p_'+str(i*101+4) for i,p in enumerate(sorted(prednames))}
    def atom(a,rulepart=False):
        return Atom(preds[a.pred],tuple(mapping.get(x,x) if rulepart else mapping[x] for x in a.args))
    new_rule=Rule(rule.action,rule.params,tuple(atom(a,True) for a in rule.conditions),
                  tuple(atom(a,True) for a in rule.additions),
                  tuple(atom(a,True) for a in rule.removals))
    new_world=World({mapping[k]:v for k,v in world.entities.items()},
                    frozenset(atom(a) for a in world.facts),{action.name:new_rule})
    new_action=Action(action.name,tuple(mapping[a] for a in action.args))
    return new_world,new_action,mapping,preds


def test_relabeling_objects_and_predicates_is_exactly_equivariant(model):
    a,b=make_pair(81111,split='eval',kind='effect_swap',condition_count=6)
    for trial in (a,b):
        original=predict(model,trial.world,trial.action)
        w2,a2,m,p=_rename(trial.world,trial.action)
        new=predict(model,w2,a2)
        def tr(f):return Atom(p[f.pred],tuple(m[x] for x in f.args))
        assert new.valid==original.valid
        assert new.probability==pytest.approx(original.probability,abs=1e-6)
        assert new.state.facts==frozenset(tr(f) for f in original.state.facts)


def test_sparse_edits_preserve_unaffected_facts(model):
    x,_=make_pair(90044,split='eval',kind='deletion_swap',condition_count=4)
    o=predict(model,x.world,x.action)
    allowed={Atom(f.pred,tuple(x.action.args[x.world.rules[x.action.name].params.index(s)]
                                for s in f.args))
              for f in x.world.rules[x.action.name].additions+x.world.rules[x.action.name].removals}
    assert (x.world.facts ^ o.state.facts).issubset(allowed)
    assert o.state.facts==x.truth.facts


def test_independent_candidates_no_state_or_rule_executor(model):
    import twm_v30.model as module
    tree=ast.parse(inspect.getsource(module))
    imports=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
    assert 'twm.oracle' not in imports
    assert 'twm_v30.data' not in imports
    assert 'twm_v30.benchmark' not in imports
    assert 'twm_v30.train' not in imports
    assert sum(p.numel() for p in model.parameters())>100


def test_absent_rule_no_unjustified_effect(model):
    a,_=make_pair(41115,split='eval',condition_count=2)
    empty=World(a.world.entities,a.world.facts,{})
    result=predict(model,empty,a.action)
    # This test is a good guard against a class of false positives.
    assert result.valid is False
    assert result.state.facts==empty.facts


def test_two_step_rollout_and_counterfactual_rule_change(model):
    from twm.oracle import step  # test oracle only, not inference
    ps=('actor','item','target','extra')
    take=Rule('take',ps,(Atom('near',('actor','item')),),
              (Atom('owns',('actor','item')),),(Atom('near',('actor','item')),))
    unlock=Rule('unlock',ps,(Atom('owns',('actor','item')),
                             Atom('fits',('item','target'))),
                (Atom('unlocked',('target',)),),(Atom('locked',('target',)),))
    original=World({x:'entity' for x in ('sam','apple','door','filler')},
                   frozenset((Atom('near',('sam','apple')),
                              Atom('fits',('apple','door')),
                              Atom('locked',('door',)))),
                   {'take':take,'unlock':unlock})
    args=('sam','apple','door','filler')
    action1=Action('take',args)
    action2=Action('unlock',args)
    result1=predict(model,original,action1)
    truth1,valid1=step(original,action1)
    assert result1.valid==valid1 and result1.state.facts==truth1.facts
    result2=predict(model,result1.state,action2)  # model's OWN world
    truth2,valid2=step(truth1,action2)
    assert result2.valid==valid2 and result2.state.facts==truth2.facts
    altered=result1.state.copy()
    altered.rules['unlock']=Rule('unlock',ps,(Atom('owns',('actor','item')),
                                                Atom('powers',('item','target'))),
                                   unlock.additions,unlock.removals)
    blocked=predict(model,altered,action2)
    truth3,valid3=step(altered,action2)
    assert not blocked.valid and not valid3
    assert blocked.state.facts==truth3.facts==altered.facts


def test_declared_unconditional_rule_is_not_confused_with_missing_rule(model):
    trial,_=make_pair(91091,split='eval',kind='effect_swap',condition_count=3)
    rule=trial.world.rules[trial.action.name]
    unconditional=Rule(rule.action,rule.params,tuple(),rule.additions,rule.removals)
    w=World(trial.world.entities,trial.world.facts,{trial.action.name:unconditional})
    from twm.oracle import step
    truth,valid=step(w,trial.action)
    got=predict(model,w,trial.action)
    assert got.valid==valid is True
    assert got.state.facts==truth.facts
