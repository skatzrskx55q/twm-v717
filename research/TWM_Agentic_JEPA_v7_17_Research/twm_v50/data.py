"""TRAIN/EVAL ONLY. World-law oracle is here, not in model or inference."""
from .representation import GraphState
import random

def make_graph(seed: int, *, split='train', law='toggle'):
    """Draw independently randomized typed graphs; train/test seeds never overlap."""
    rng = random.Random(seed)
    if split == 'train':
        c, r, l = rng.randint(2, 3), rng.randint(2, 4), rng.randint(2, 5)
    elif split == 'val':
        c, r, l = rng.randint(2, 4), rng.randint(3, 5), rng.randint(3, 6)
    else:  # structurally larger, not just renamed training instances
        c, r, l = rng.randint(3, 5), rng.randint(5, 7), rng.randint(5, 8)
    types = (0,) * c + (1,) * r + (2,) * l
    edges = set()
    for ctrl in range(c):
        choices = rng.sample(range(c, c+r), k=rng.randint(1, min(r, 3)))
        for rel in choices:
            edges.add((ctrl, rel, 0))
    for rel in range(c, c+r):
        choices = rng.sample(range(c+r, c+r+l), k=rng.randint(1, min(l, 3)))
        for lamp in choices:
            edges.add((rel, lamp, 1))
    # Semantically irrelevant distractor links; can form loops and cross-type links.
    for _ in range(rng.randint(0, c+r+l)):
        a, b = rng.sample(range(c+r+l), 2)
        edges.add((a, b, 2))
    bits = tuple(int(rng.random() < (0.77 if typ != 2 else .50)) for typ in types)
    kinds = (0, 0, 0, 1, 2)  # equal family is not required, but press is hardest
    kind = rng.choice(kinds)
    selected = rng.randrange(c) if kind != 1 else rng.randrange(c, c+r)
    ids = tuple(f'{split}_{seed}_{i}' for i in range(len(types)))
    return GraphState(types, tuple(sorted(edges)), bits, (kind, selected), ids)


def oracle_next(x: GraphState, law='toggle'):
    """Private ground truth, NEVER used by inference modules."""
    kind, target = x.action
    result = list(x.bits)
    if kind == 1 or kind == 2:
        result[target] = 1 - result[target]
    elif kind == 0 and x.bits[target]:
        relays = {v for u, v, r in x.edges if r == 0 and u == target and x.bits[v]}
        counts = {}
        for u, v, r in x.edges:
            if r == 1 and u in relays:
                counts[v] = counts.get(v, 0) + 1
        for lamp, count in counts.items():
            enabled = (count > 0 if law in ('toggle', 'set') else count % 2 == 1)
            if enabled:
                result[lamp] = 1 if law == 'set' else 1 - result[lamp]
    return tuple(result)


def sample(seed, split='train', law='toggle', rollout_steps=1):
    x = make_graph(seed, split=split)
    if rollout_steps <= 1:
        return x, oracle_next(x, law)
    rng = random.Random(seed * 31 + 1234)
    seq = []
    for _ in range(rollout_steps):
        k = rng.choice((0, 0, 1, 2))
        valid = [i for i, typ in enumerate(x.types) if typ == (1 if k == 1 else 0)]
        x = x.with_action(k, rng.choice(valid))
        nxt = oracle_next(x, law)
        seq.append((x, nxt))
        x = x.new_bits(nxt)
    return seq


