"""Inference-only API: no import of data generator, training labels, or oracle."""
import torch
from .model import UnifiedWorldModel
from twm.schema import Atom


@torch.no_grad()
def predict(model: UnifiedWorldModel, world, action, *, threshold=0.5):
    # Data serialization is syntactic and independent from world laws.
    # Local import is inference-safe: data.from_world/make_batch never call oracle.
    from .representation import encode_world
    graph, before, edges, mask, features = encode_world(world, action)
    new_bits, scores = model.predict_bits(features, edges, mask, threshold)
    result_bits = tuple(int(v) for v in new_bits[0, :len(graph.types)].tolist())
    nxt = graph.new_bits(result_bits)
    candidate_state, _ = nxt.to_world()
    added = frozenset(candidate_state.facts - world.facts)
    removed = frozenset(world.facts - candidate_state.facts)
    return candidate_state, {'added': added, 'removed': removed,
                             'scores': scores[0, :len(graph.types)].tolist()}
