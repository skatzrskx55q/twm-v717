"""Inference-safe typed graph representation. No oracle imports."""
import torch
from dataclasses import dataclass, replace
from twm.schema import World, Atom, Action

TYPE_NAMES = ('control', 'relay', 'lamp')
ACTION_NAMES = ('press', 'switch_gate', 'arm')
EDGE_NAMES = ('wire', 'feeds', 'near')
STATE_NAMES = ('armed', 'open', 'lit')


@dataclass
class GraphState:
    types: tuple[int, ...]
    edges: tuple[tuple[int, int, int], ...]
    bits: tuple[int, ...]
    action: tuple[int, int]
    ids: tuple[str, ...]

    def new_bits(self, bits):
        return replace(self, bits=tuple(int(x) for x in bits))

    def with_action(self, kind, node):
        return replace(self, action=(kind, node))

    def permute(self, old_position_order):
        old_position_order = tuple(old_position_order)
        if sorted(old_position_order) != list(range(len(self.types))):
            raise ValueError('Expected a permutation')
        old_to_new = {old: new for new, old in enumerate(old_position_order)}
        return GraphState(tuple(self.types[i] for i in old_position_order),
                          tuple((old_to_new[a], old_to_new[b], r) for a, b, r in self.edges),
                          tuple(self.bits[i] for i in old_position_order),
                          (self.action[0], old_to_new[self.action[1]]),
                          tuple('new_entity_' + str(i) for i in range(len(self.types))))

    def to_world(self):
        entities = {name: TYPE_NAMES[typ] for name, typ in zip(self.ids, self.types)}
        facts = set()
        for a, b, r in self.edges:
            facts.add(Atom(EDGE_NAMES[r], (self.ids[a], self.ids[b])))
        for idx, bit in enumerate(self.bits):
            if bit:
                facts.add(Atom(STATE_NAMES[self.types[idx]], (self.ids[idx],)))
        return World(entities, frozenset(facts), {}), Action(ACTION_NAMES[self.action[0]], (self.ids[self.action[1]],))

    @classmethod
    def from_world(cls, world: World, action: Action):
        ids = tuple(world.entities)
        names = {name: i for i, name in enumerate(ids)}
        try:
            types = tuple(TYPE_NAMES.index(world.entities[k]) for k in ids)
            edges, bits = [], [0] * len(ids)
            for atom in world.facts:
                if atom.pred in EDGE_NAMES and len(atom.args) == 2:
                    edges.append((names[atom.args[0]], names[atom.args[1]], EDGE_NAMES.index(atom.pred)))
                elif atom.pred in STATE_NAMES and len(atom.args) == 1:
                    idx = names[atom.args[0]]
                    if atom.pred != STATE_NAMES[types[idx]]:
                        raise ValueError('Wrong state predicate for type')
                    bits[idx] = 1
                else:
                    raise ValueError('Unknown predicate or arity')
            if len(action.args) != 1:
                raise ValueError('Expected unary action')
            k = ACTION_NAMES.index(action.name)
            target = names[action.args[0]]
        except (KeyError, ValueError) as exc:
            raise ValueError('World outside the v5.0 supported schema') from exc
        if types[target] != (1 if k == 1 else 0):
            raise ValueError('Invalid action argument type')
        return cls(types, tuple(sorted(edges)), tuple(bits), (k, target), ids)


def encode_graphs(examples, device='cpu'):
    """Only pads and encodes known facts; `next bits` are inputs solely as training targets."""
    bs = len(examples)
    n = max(len(g.types) for g, _ in examples)
    features = torch.zeros(bs, n, 8, device=device)
    edges = torch.zeros(bs, 5, n, n, device=device)
    before = torch.zeros(bs, n, device=device)
    nxt = torch.zeros(bs, n, device=device)
    mask = torch.zeros(bs, n, dtype=torch.bool, device=device)
    for b, (g, labels) in enumerate(examples):
        count = len(g.types)
        mask[b, :count] = True
        for i, typ in enumerate(g.types):
            features[b, i, typ] = 1
            features[b, i, 3] = g.bits[i]
            features[b, i, 4 + g.action[0]] = 1
            features[b, i, 7] = int(i == g.action[1])
        before[b, :count] = torch.tensor(g.bits, device=device, dtype=torch.float)
        nxt[b, :count] = torch.tensor(labels, device=device, dtype=torch.float)
        for a, c, r in g.edges:
            edges[b, r, c, a] = 1
            if r in (0, 1):
                edges[b, r+3, a, c] = 1
            else:
                edges[b, r, a, c] = 1
    return features, edges, before, nxt, mask


def encode_world(world: World, action: Action):
    g = GraphState.from_world(world, action)
    features, edges, before, _, mask = encode_graphs([(g, g.bits)])
    return g, before, edges, mask, features
