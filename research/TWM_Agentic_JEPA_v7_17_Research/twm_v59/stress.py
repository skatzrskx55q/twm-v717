"""Adversarial and OOD audits; teacher used ONLY in this evaluation module."""
import json,random
from dataclasses import replace
from pathlib import Path
from twm.schema import Atom,World
from twm_v58.stress import six_conditions
from twm_v58.train import permutation_world
from twm_v58.evaluate import load_models
from twm_v56.pair_teacher import reference_next_pair
from .edge_retrieval import predict_sparse_edges,seed_pairs,UnsupportedSparseBinding


def unrelated_binary_facts(seed,*,noise=400,keys=12,doors=12,edges=1):
    world,action=permutation_world(seed,keys=keys,doors=doors,edges=edges)
    rng=random.Random(seed*17+99)
    entities=sorted(world.entities)
    facts=set(world.facts)
    for i in range(noise):
        # Unique predicates and random arguments; do NOT assert applicability
        # by their syntactic names at inference.
        facts.add(Atom('opaque_noise_'+str(seed)+'_'+str(i),
                       (rng.choice(entities),rng.choice(entities))))
    return World(world.entities,frozenset(facts),world.rules),action


def unsupported_independent_roles(seed):
    world,action=permutation_world(seed,keys=5,doors=5,edges=2)
    rule=world.rules[action.name]
    # The anchor clause is removed: two independent role constraints may
    # yield a Cartesian set of valid interactions. We must abstain rather
    # than misrepresent this as a supported sparse-join case.
    clauses=(rule.conditions[0],rule.conditions[2])
    return World(world.entities,world.facts,
                 {action.name:replace(rule,conditions=clauses)}),action


def run(*,count=12,path='results_v59/stress_ood.json'):
    import torch
    torch.set_num_threads(1)
    families={
      'unseen_six_conditions':lambda s:six_conditions(s),
      'nonmatching_binary_noise_120':lambda s:unrelated_binary_facts(s,noise=120),
      'nonmatching_binary_noise_400':lambda s:unrelated_binary_facts(s,noise=400),
      'wide_sparse_50':lambda s:permutation_world(s,keys=50,doors=50,edges=1),
    }
    report={'version':'5.9','heldout_seed_start':97_000_000,'families':{},
            'unsupported':{}}
    for i,(name,gen) in enumerate(families.items()):
        row={}
        for j,seed in enumerate((11,12,13)):
            transition,_,verifier=load_models(seed,60+j,7+j)
            exact=missed=failed=screened=0;failures=[]
            for k in range(count):
                w,a=gen(97_000_000+i*1000+k)
                try:
                    got,meta=predict_sparse_edges(transition,verifier,w,a)
                    gold=reference_next_pair(w,a)
                    exact+=int(got.facts==gold.facts)
                    screened+=meta['screened_pairs']
                    if got.facts!=gold.facts and len(failures)<5:
                        failures.append({'seed':97_000_000+i*1000+k,
                            'missing_facts':len(gold.facts-got.facts),
                            'extra_facts':len(got.facts-gold.facts)})
                except Exception as ex:
                    failed+=1
                    if len(failures)<5:failures.append({'seed':97_000_000+i*1000+k,
                        'reason':type(ex).__name__+': '+str(ex)})
            row[str(seed)]={'total':count,'exact':exact,'errors':failed,
                            'screened_pairs':screened,'failures':failures}
            print(name,seed,exact,'/',count,'errors',failed,'screened',screened,flush=True)
        report['families'][name]=row
    for i in range(8):
        world,action=unsupported_independent_roles(99_000_000+i)
        try:
            seed_pairs(world,action)
            result='unexpected_accept'
        except UnsupportedSparseBinding:
            result='explicit_abstention'
        report['unsupported'][str(i)]=result
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(report,indent=2,ensure_ascii=False))
    return report

if __name__=='__main__':run()
