"""Strictly separated world-level OOD and invariance tests; no teacher in infer."""
import argparse,json,collections
from dataclasses import replace
from pathlib import Path
import torch
from .model import RuleEditor
from .world import DOMAINS,sample_world,oracle,predict_world,World

def renamed(world):
    mapping={world.actor:'new_actor', **{e:f'z_{i*31+7}' for i,e in enumerate(reversed(world.entities))}}
    facts=frozenset((p,mapping[u],mapping[v]) for p,u,v in world.facts)
    result=World(mapping[world.actor],tuple(mapping[e] for e in reversed(world.entities)),facts,world.rule,world.domain)
    return result,mapping

def run_checkpoint(model, seed_base=90000, worlds_per_group=30):
    model.eval()
    groups={
      'rooms_seen_3':('rooms',3,6),
      'factory_heldout_domain_3':('factory',3,7),
      'warehouse_heldout_domain_3':('warehouse',3,9),
      'magic_heldout_domain_3':('magic',3,7),
      'biology_unseen_names_3':('biology',3,8),
      'new_symbol_names_3':('novel_symbols',3,8),
      'rooms_unseen_4_conditions':('rooms',4,7),
      'new_symbols_unseen_4_conditions':('novel_symbols',4,10),
      'rooms_15_objects':('rooms',3,15),
    }
    output={}; failure_examples={}
    for gi,(name,(domain,k,n)) in enumerate(groups.items()):
        correct=0; no_change_correct=0; changed_correct=0; changes=0; example=None
        for j in range(worlds_per_group):
            w=sample_world(seed_base+gi*1000+j,domain=domain,n=n,num_conditions=k,negated=True)
            truth=oracle(w); pred=predict_world(model,w)
            correct+=(pred==truth)
            if truth!=w.facts:
                changes+=1; changed_correct+=(pred==truth)
            else:no_change_correct+=(pred==truth)
            if pred!=truth and example is None:
                example={'seed':seed_base+gi*1000+j,'predicted_diff':len(pred.symmetric_difference(truth))}
        output[name]={'exact':int(correct),'total':worlds_per_group,'changed':changes,'changed_correct':int(changed_correct),'noop_correct':int(no_change_correct)}
        if example:failure_examples[name]=example
    # pure renumbering and record-order perturbation invariance
    permutation=0; perm_correct=0
    for j in range(worlds_per_group):
        w=sample_world(seed_base+14000+j,'novel_symbols',8,3)
        altered,m=renamed(w)
        expected=frozenset((p,m[u],m[v]) for p,u,v in predict_world(model,w))
        got=predict_world(model,altered)
        permutation+=(got==expected)
        perm_correct+=(got==oracle(altered))
    output['identifier_permutation_equivariance']={'exact':permutation,'total':worlds_per_group,'world_exact':perm_correct}
    # from same world change ONLY effect sign to ensure correct counterfactual.
    pairs=0; both=0; differing=0
    for j in range(worlds_per_group):
        w=sample_world(seed_base+16000+j,'novel_symbols',8,3)
        w2=replace(w,rule=replace(w.rule,add=not w.rule.add))
        a=oracle(w);b=oracle(w2)
        if a != b:differing+=1
        both+=(predict_world(model,w)==a and predict_world(model,w2)==b)
        pairs+=1
    output['counterfactual_effect_polarity']={'both_correct':both,'total':pairs,'discriminating':differing}
    return {'groups':output,'failure_examples':failure_examples,'design':'evaluation worlds generated independently; oracle never used in predict_world; training uses synthetic atom features'}

def load(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    model=RuleEditor();model.load_state_dict(d['state_dict']);model.eval()
    return model

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',default='checkpoints_v70/rule_editor_seed700.pt');p.add_argument('--out',default='results_v70/heldout_seed700.json')
    a=p.parse_args();data=run_checkpoint(load(a.checkpoint));Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(data['groups'],indent=2))
