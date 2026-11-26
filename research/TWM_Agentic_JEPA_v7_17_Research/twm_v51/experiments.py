"""TRAINING/EVALUATION ONLY: external worlds generating observations.
Never import into inference modules (adaptive.py or future API).
"""
import random
from twm_v50.data import make_graph, oracle_next


def external_next(g, law):
    """Synthetic environment used ONLY for training/evaluation labels."""
    if law in ('toggle','set','parity'):
        return oracle_next(g,law)
    if law == 'clear':
        # Identify enabled targets in the synthetic simulator, not in inference.
        empty=g.new_bits(tuple(0 if t==2 else b for t,b in zip(g.types,g.bits)))
        active=oracle_next(empty,'set')
        out=list(oracle_next(g,'toggle'))
        for i,typ in enumerate(g.types):
            if typ==2 and active[i]==1:
                out[i]=0
        return tuple(out)
    raise ValueError('Unknown evaluation-world law')



def world_views(seed, *, law='set', support_count=12, query_count=12,
                split='test', noise=0, support_seed_offset=0):
    """One fixed world graph; distinct observed configurations for support/query.

    The held-out query configurations are not used in observe/fit and are never
    used by selection of hyperparameters; they're available only to benchmark.
    """
    rng=random.Random(seed*1009+351+support_seed_offset)
    foundation=make_graph(seed,split=split)
    used=set()
    def view():
        for attempt in range(20000):
            bits=[]
            for t in foundation.types:
                prob=.84 if t!=2 else .5
                bits.append(int(rng.random()<prob))
            kind=rng.choices((0,1,2),(8,1,1))[0]
            choices=[i for i,t in enumerate(foundation.types) if t == (1 if kind==1 else 0)]
            node=rng.choice(choices)
            outcome=foundation.new_bits(bits).with_action(kind,node)
            key=(outcome.bits,outcome.action)
            if key in used: continue
            used.add(key)
            label=external_next(outcome,law)
            return outcome,label
        raise RuntimeError('Cannot find new configuration')
    observations=[]
    for _ in range(support_count):
        g,y=view()
        if noise>0:
            y=tuple(1-v if rng.random()<noise else v for v in y)
        observations.append((g,y))
    queries=[view() for _ in range(query_count)]
    return observations,queries
