"""EVALUATION ONLY: generate counterfactual possible laws and obtain oracle outcomes.

None of this module is imported by twm_v33.active at inference.
Candidate hypotheses are explicitly provided, not inferred from observations.
"""
from __future__ import annotations
from dataclasses import dataclass
import random
from twm.schema import Atom,World,Rule,Action
from twm.oracle import step
from .active import Hypothesis,Probe,Outcome


@dataclass
class Episode:
    initial: World
    hypotheses: list[Hypothesis]
    probes: list[Probe]
    truth_index: int

    def measure(self,probe:Probe)->Outcome:
        w=World(dict(self.initial.entities),self.initial.facts,
                dict(self.hypotheses[self.truth_index].rules))
        post,valid=step(w,probe.action)
        return Outcome(valid,frozenset(post.facts))


def generate(seed:int,n_hypotheses=4,n_probes=7,distractors=2,
             split='train', allow_invalid=True, challenge=False)->Episode:
    """Set up a hidden-law identification game with reproducible resets.

    Each candidate has different potential effects or preconditions. Some probes
    are uninformative, others separate possible laws. Nothing about hidden law
    is delivered to the inference-time ActiveWorldLearner beyond candidates.
    """
    if not 2<=n_hypotheses<=12:raise ValueError('bad hypothesis count')
    if n_probes<3:raise ValueError('not enough probe candidates')
    rng=random.Random(seed)
    root=f'{split}_run_{seed}'
    x=f'{root}_device'
    extra=(f'{root}_port', f'{root}_relay', f'{root}_load') if challenge else ()
    entity_ids=(x,)+extra
    basefacts={Atom('ready_'+root,(x,))}
    if challenge:
        basefacts.update({Atom('link_'+root,(x,extra[0])),
                          Atom('triple_'+root,(x,extra[0],extra[1])),
                          Atom('quad_'+root,(x,extra[0],extra[1],extra[2]))})
        for j in range(13):
            basefacts.add(Atom(f'noise_{j}_{root}',tuple(rng.sample(entity_ids, rng.randint(1,4)))))
    world=World({e:'unknown-device' for e in entity_ids},frozenset(basefacts),{})
    # Columns of codebook: probe-wise law signatures. Ensure all hypotheses
    # are distinguishable across whole probe menu, otherwise flag in benchmark.
    for _ in range(100):
        codes=[]
        for j in range(n_probes):
            if j<distractors:
                codes.append([0]*n_hypotheses)
            else:
                modes=[0,1,2] if allow_invalid else [0,1]
                codes.append([rng.choice(modes) for _ in range(n_hypotheses)])
        rows=[tuple(c[i] for c in codes) for i in range(n_hypotheses)]
        if len(set(rows))==n_hypotheses and any(len(set(column))>1 for column in codes):break
    else:raise RuntimeError('Could not build distinguishing probes')
    probes=[]
    for j in range(n_probes):
        name=f'probe_{j}_{root}'
        cost=round(rng.uniform(.8,2.3),2)
        probes.append(Probe(name,Action(name,entity_ids),cost))
    hypotheses=[]
    for i in range(n_hypotheses):
        rules={}
        for j,probe in enumerate(probes):
            mode=codes[j][i]
            variables=('target','port','relay','load') if challenge else ('target',)
            present=(Atom('ready_'+root,('target',)),)
            if challenge:
                present+=(Atom('link_'+root,('target','port')),
                          Atom('triple_'+root,('target','port','relay')),
                          Atom('quad_'+root,('target','port','relay','load')))
            pre=present if mode!=2 else present[:-1]+(Atom('absent_'+root,variables),)
            # In challenge set, test unseen 4-place conditions/effects, and
            # 13 irrelevant facts. Their semantics are still explicitly declared.
            effect_args=variables if challenge else ('target',)
            add=(Atom(f'response_{j}_{mode}_{root}',effect_args),)
            rules[probe.action.name]=Rule(probe.action.name,variables,pre,add,tuple())
        hypotheses.append(Hypothesis(f'law_{i}',rules))
    return Episode(world,hypotheses,probes,rng.randrange(n_hypotheses))
