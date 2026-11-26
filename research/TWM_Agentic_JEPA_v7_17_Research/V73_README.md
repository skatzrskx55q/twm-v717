# TWM v7.3 Research — Graph-input Object Editor

**Date:** 2026-10-25. **Status:** reproducible infrastructure / negative improvement test.

The new `twm_v73` package accepts a **raw state graph** (one actor node, a variable number of entity nodes, law-selected predicate adjacency tensors, resource attributes and typed law slots). `encode_graph` does not generate the complete list of binding tuples or per-pair truth vectors. Binding and N×N edit proposals are assembled in `ObjectGraphEditor.forward_graph`.

Neural outputs jointly propose acceptance, relation edits, source and destination quantity deltas. The decoder applies *all* proposed edits, with no rule-engine validity gate, no clamping and no reference-teacher calls.

This does **not** eliminate the quadratic output or solve grounding: the graph tensor and model's internal pair scorer are both O(N²), role interpretation is explicitly typed, law operators are a small fixed grammar, and numeric magnitudes still come from `law.amount`. Message passing has **not** been shown to improve autonomous accuracy. The model lacks independent, persistent latent memory.

## Model variants

- `checkpoint_731.pt`: v7.2 seed 722 frozen + learned graph-message residual, first experiment.
- `checkpoint_732.pt`: v7.2 seed 721 frozen + learned graph-message residual, second experiment (regression).
- `checkpoint_733.pt`: v7.2 seed 722 frozen + entity-only residual (no relational messages), control.
- `checkpoint_734.pt`: trained from random initialization, without pre-trained v7.2 weights (negative scratch test).
- Existing `checkpoints_v72/` are preserved unmodified. Historical v7.2 remains the better-supported experimental baseline.

## Reproduce

At archive root, with Python, PyTorch, NumPy and pytest available:

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m twm_v73.train --seed 731 --steps 360 --per-domain 120 --base checkpoints_v72/checkpoint_722.pt
python -m twm_v73.train --seed 732 --steps 480 --per-domain 140 --base checkpoints_v72/checkpoint_721.pt
python -m twm_v73.train --seed 733 --steps 480 --per-domain 140 --base checkpoints_v72/checkpoint_722.pt --ablation
python -m twm_v73.train --seed 734 --steps 1800 --per-domain 280 --scratch
python -m twm_v73.evaluate --checkpoint checkpoints_v73/checkpoint_731.pt --out /tmp/v73_eval.json --seed 97300 --group-size 100 --episodes 12
python -m twm_v73.evaluate --base-checkpoint checkpoints_v72/checkpoint_722.pt --out /tmp/v72_parent_eval.json --seed 97300 --group-size 100 --episodes 12
python -m twm_v73.evaluate --checkpoint checkpoints_v73/checkpoint_731.pt --ablate-messages --out /tmp/v73_no_messages_eval.json --seed 98421 --group-size 80 --episodes 8
python -m twm_v73.summary --results results_v73
python -m pytest -q tests
```

The two fixed independent benchmark seeds are 97300 (700 single-step worlds, 12 episodes per rollout setting) and 98421 (560 worlds, 8 episodes per rollout setting). The `results_v73` directory contains all raw audits, message ablations, losses, regression logs, and `summary.json`. Results may vary across Torch versions/hardware.

## What was confirmed

- Identical predictions to v7.2 before fitting the residual, for the same v7.2 model checkpoint.
- No candidate-pair preprocessing in the input adapter; entities and relations can be renamed and reordered consistently.
- Graph message path has a nonzero training gradient.
- The graph model can process input worlds of 4–40 entities (the API budget is 65).
- Two independently seeded heldout experiments, plus direct graph-message ablations.
- The graph-message architecture **did not** outperform the no-message control consistently; training from scratch failed substantially.
- Full historical regression passed (1119 passed, 1 expected xfail on the release test environment).

For scientific interpretation and limitations in Russian see `V73_LOCAL_DEVELOPMENT.md` or the external `TWM_V73_Development_Report_RU.md`.
