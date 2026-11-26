"""TRAIN/EVAL ONLY. Hidden causal truth lives here, never in model.py."""
import random
from dataclasses import dataclass
from twm.schema import World,Atom,Action
from twm_v23.types import Demonstration
from .model import ProbeRequest,ProbeObservation,CONTEXTS

@dataclass
class CausalTask:
    demo: Demonstration
    source_observations: tuple
    target: World
    action: Action
    expected: World
    hidden_source_profiles: dict
    hidden_target_profiles: dict
    hidden_target_for_main: str
    heldout_context: tuple
    category: str
    def observe_target(self,request,noise=0.,rng=None):
        """An EXTERNAL experiment; callers may feed the result to the agent."""
        return observe(self.target,self.action.args[0],self.hidden_target_profiles,
                       request,noise=noise,rng=rng)

def observe(world,anchor,profiles,request,noise=0.,rng=None):
    from .model import relation_endpoints
    if request.relation not in profiles:raise ValueError('not an accessible relation')
    idx=CONTEXTS.index(request.context)
    before=world.with_facts({a for a in world.facts if not a.pred.startswith('ctx_')}
       | {Atom(f'ctx_{i}',(anchor,)) for i,v in enumerate(request.context) if v})
    end=relation_endpoints(world,anchor)[request.relation]
    bit=profiles[request.relation][idx]
    if noise and rng.random()<noise:bit=1-bit
    after=before.with_facts(set(before.facts)|({Atom('probe_response',(end,))} if bit else set()))
    return ProbeObservation(request,before,after)

def make_task(rng,relations=3,arity=2,category='matched',balanced=True):
    if not 2<=relations<=4:raise ValueError('supported benchmark relations 2..4')
    if arity not in (2,3,4):raise ValueError('supported arity 2..4')
    main=0
    distinct=[]
    while len(distinct)<relations:
        p=tuple(rng.randrange(2) for _ in range(8))
        if 2<=sum(p)<=6 and p not in distinct:distinct.append(p)
    if category=='novel':
        # Replaces semantic identity of the MAIN link with a genuinely
        # new response table; changed target law is never told to agent.
        source=distinct[0];options=[i for i in range(8) if source[i]==1]
        rng.shuffle(options)
        new=list(source)
        for i in options[:2]:new[i]=0
        for i in [i for i in range(8) if source[i]==0][:1]:new[i]=1
        if tuple(new) in distinct:new=tuple(1-x for x in source)
        target_laws=[tuple(new),*distinct[1:]]
    else:target_laws=list(distinct)
    order=list(range(relations));rng.shuffle(order)
    src_root=f's_{rng.getrandbits(40):010x}';tgt_root=f't_{rng.getrandbits(40):010x}'
    src_pred=[f'src_relation_{i}' for i in range(relations)]
    tgt_pred=[f'tgt_relation_{rng.getrandbits(48):012x}_{i}' for i in range(relations)]
    ctx_extra_s=[f's_ctx_{i}_{src_root}' for i in range(arity-2)]
    ctx_extra_t=[f't_ctx_{i}_{tgt_root}' for i in range(arity-2)]
    src_end=[f's_end_{i}_{src_root}' for i in range(relations)]
    tgt_end=[f't_end_{i}_{tgt_root}' for i in range(relations)]
    src_ent={src_root:'item',**{x:'item' for x in src_end},**{x:'context' for x in ctx_extra_s}}
    tgt_ent={tgt_root:'item',**{x:'item' for x in tgt_end},**{x:'context' for x in ctx_extra_t}}
    src_facts={Atom(src_pred[i],(src_root,src_end[i],*ctx_extra_s)) for i in range(relations)}
    tgt_facts={Atom(tgt_pred[i],(tgt_root,tgt_end[i],*ctx_extra_t)) for i in range(relations)}
    source=World(src_ent,frozenset(src_facts),{});target=World(tgt_ent,frozenset(tgt_facts),{})
    sa=Action('tap',(src_root,));ta=Action('tap',(tgt_root,))
    demonstration=Demonstration(source,sa,source.with_facts(src_facts|{Atom('lit',(src_end[0],))}))
    src_truth={src_pred[i]:distinct[i] for i in range(relations)}
    tgt_truth={tgt_pred[j]:target_laws[order[j]] for j in range(relations)}
    if category=='novel':
        mapped=None
    else:mapped=tgt_pred[order.index(0)]
    source_obs=tuple(observe(source,src_root,src_truth,ProbeRequest(pred,ctx))
         for pred in src_pred for ctx in CONTEXTS)
    # Holdout selected where source-main gate fires, never used for target probes.
    active=[ctx for i,ctx in enumerate(CONTEXTS) if distinct[0][i]==1]
    heldout=rng.choice(active)
    ctxfacts={Atom(f'ctx_{i}',(tgt_root,)) for i,b in enumerate(heldout) if b}
    target=target.with_facts(tgt_facts|ctxfacts)
    exp=target if mapped is None else target.with_facts(set(target.facts)|{Atom('lit',(tgt_end[order.index(0)],))})
    return CausalTask(demonstration,source_obs,target,ta,exp,src_truth,tgt_truth,
                       mapped,heldout,category)
