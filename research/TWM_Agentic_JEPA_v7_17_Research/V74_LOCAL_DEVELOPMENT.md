# TWM v7.4 — record of a negative but reproducible experiment

- Date: 25 October 2026.
- Research goal: learn grounding of law argument roles on the raw graph from scratch without inheriting v7.2 weights. This is a small step towards learned law binding, not free-form law understanding.
- `twm_v74/model.py`: learned role selector, soft bilinear fact grounding, shared clause/resource neural processing, four output heads, optional coupled head ablation.
- `twm_v74/train.py`: deterministic synthetic train data; explicit training-only atom labels; optional hard-negative replay. Original v7.3 decoder is unchanged and cannot call the oracle.
- `twm_v74/evaluate.py`: unchanged v7.3 independent evaluation suite.

## Checkpoints and ablations

| Model | Training setup | Exact full state+event on common 280 worlds | Invalid outputs | Counterfactual pairs | Complete 35-step histories (6 attempts) |
|---|---|---:|---:|---:|---:|
| v7.3 scratch, checkpoint 734 | legacy random-init graph model | 174 | 57 | 24/30 | 0/6 |
| v7.4 seed 741 | 700 steps, role-grounding | 189 | 91 | 27/30 | 0/6 |
| v7.4 seed 742 | 1250 steps, stronger positive weighting | **195** | 73 | 25/30 | 0/6 |
| v7.4 seed 743 | 1500 steps, lower positive weighting | 190 | 77 | 27/30 | 0/6 |
| v7.4 seed 745 | hard-negative replay from 742 | 180 | **27** | 7/30 | 0/6 |
| v7.4 seed 746 | train-from-scratch coupled output logits | 189 | 87 | 27/30 | 0/6 |
| v7.2 checkpoint 722 | historical inherited architecture | **272** | **2** | **30/30** | **2/6** |

Four groups of histories are also stored, with 35 and 90 steps and one/two planted pairs, 3 episodes each. All v7.4 candidates score 0/3 in every group. This is not a result from 20 or more independent rollouts. Invalid outputs are counted by world; no invalid state is repaired. All evaluations use the same seed `974000` and seven sets of 40 worlds.

## Learned binding

The learned 3x3 role selection probability matrix for seed 742 has diagonal entries approximately 0.985, 0.992, 0.984, despite random starting weights. This validates learning of the small three-role alignment mechanism, not general variable binding. Permutation of entity IDs is exact (30/30) for every model; the outer loop remains object-order equivariant.

## Caveats and next work

The training and evaluation suites share the same syntactic grammar; unknown domain names, larger graphs and different resource quantities do *not* mean novel law operators. The graph adapter still knows the predicate names in the clauses and selects adjacency matrices; the decoder still maps class indices onto typed effects. Thus v7.4 is a constrained proof-of-concept of neural grounding, not a universal simulator. The harder bottleneck is reliable *rejection* of nearly legal candidate pairs. Positive-class weighting increases recall but causes false edits; hard-negative replay reduces invalid values yet degrades both exact state and counterfactual accuracy. Next work should emphasize genuinely variable operators and learnable conflict resolution with robust rejection; avoid simply expanding synthetic examples.
