# TWM v7.0 Research — rule-conditioned relational generalization

This is a **separate research branch**, not a replacement for v6.5. It studies whether a single trainable PyTorch network can learn to condition fact-edit predictions on structured Boolean rules, and whether the learned combination transfers when predicate labels, entity IDs, relation topology, object counts and number of rule conditions change.

## Supported scope

- A finite set of distinct objects plus one action actor.
- Binary ground facts `(predicate, entity_a, entity_b)`.
- 1–4 structured Boolean atomic preconditions with `required=True` or `False` (negation).
- Two free variables `x` and `y` (plus the fixed actor).
- One declared add-or-remove effect on `(effect_predicate, x, y)`.
- Autonomous state propagation: next action uses only model-produced facts.

The input compiler **does** enumerate `(x,y)` bindings, look up the presence of each individually referenced atom, and provide the declared effect address. It **does not** calculate condition conjunction, choose edit outcome, or invoke the teacher during inference. These syntactic assists mean this is not a general Text World Model and cannot support all manifesto requirements. Domain labels are arbitrary strings: transferring to `factory`, `magic`, and `biology` is principally predicate/identifier relabeling in a shared logic, **not** generalization to radically different natural laws.

## Reproduce

From the ZIP's root directory with `torch`, `numpy`, `pytest` installed:

```bash
OMP_NUM_THREADS=1 PYTHONPATH=. python -m twm_v70.train --seed 700 --steps 950 --out checkpoints_v70/rule_editor_seed700.pt
OMP_NUM_THREADS=1 PYTHONPATH=. python -m twm_v70.train --seed 701 --steps 950 --out checkpoints_v70/rule_editor_seed701.pt
OMP_NUM_THREADS=1 PYTHONPATH=. python -m twm_v70.train --seed 702 --steps 950 --out checkpoints_v70/rule_editor_seed702.pt
OMP_NUM_THREADS=1 PYTHONPATH=. python -m twm_v70.evaluate --checkpoint checkpoints_v70/rule_editor_seed700.pt --out results_v70/heldout_seed700.json
OMP_NUM_THREADS=1 PYTHONPATH=. python -m twm_v70.rollout --checkpoint checkpoints_v70/rule_editor_seed700.pt --out results_v70/rollout_seed700.json
OMP_NUM_THREADS=1 PYTHONPATH=. python -m twm_v70.ablations --checkpoint checkpoints_v70/rule_editor_seed700.pt --out results_v70/condition_counterfactual_seed700.json
OMP_NUM_THREADS=1 PYTHONPATH=. pytest -q tests/test_v70.py
```

Historical smoke: `OMP_NUM_THREADS=1 PYTHONPATH=. pytest -q tests/test_v69.py tests/test_v68.py tests/test_v65.py`

## Empirical findings

Three seeds (700/701/702): each 270/270 exact held-out worlds across nine groups, including 60/60 with four conditions never seen during training; 238/238 exact worlds with real changes. Baseline that always returns the initial world is correct in only 32/270 of those worlds. Each: 30/30 ID permutation tests, 30/30 effect-polarity counterfactual pairs, 30/30 discriminating atomic-fact counterfactual pairs. Autonomous rollout: 16/16 episodes of length 35; 560/560 exact states and 410 oracle steps with actual changes. These are synthetic tasks designed around a small Boolean operation, with a syntactically grounded rule input. They do **not** establish general world-model transfer.

## Limitations

- Not a unified continuation of the v6.5/v6.9 mixed numeric-relational neural transition.
- No natural language understanding, unknown schema or new logical operator induction.
- Not support new effect address discovery, effects across different entity bindings, multi-effect conflict, quantities, processes or three independent free variables.
- Input compiler exposes atomic truth values using symbol-identity lookups, and enumerates `O(N²)` role bindings; this is still substantial structured infrastructure.
- Default reference oracle is imported by evaluation/training scripts only, not by `predict_world`.
- No appropriate direct numerical comparison with historical v6.x metrics because benchmarks differ.

See `V70_LOCAL_DEVELOPMENT.md` and `results_v70/aggregate.json` for provenance and results. This experiment does not supersede the approved manifesto in `docs/`.
