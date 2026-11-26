# TWM v7.4 — differentiable role-grounding, trained from scratch

Experimental branch; DOES NOT replace v7.2 or solve the TWM manifesto.

## Reproducible commands

```bash
export PYTHONPATH=.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m twm_v74.train --seed 741 --steps 700 --per-domain 160
python -m twm_v74.train --seed 742 --steps 1250 --per-domain 160
python -m twm_v74.evaluate --checkpoint checkpoints_v74/checkpoint_742.pt --seed 974000 --group-size 40 --episodes 3 --out results_v74/recheck_742.json
python -m pytest -q tests/test_v74.py tests/test_v73.py tests/test_v72.py tests/test_v71.py tests/test_v70.py tests/test_release_integration.py
```

The other trained models and their training logs are included. They were run using Python APIs from `twm_v74.train`:
- `train(743, steps=1500, per_domain=200, positive_weight=12., role_temperature=.13)`
- `hard_negative_finetune('checkpoints_v74/checkpoint_742.pt', seed=745, steps=550, per_domain=110)`
- `train(746, steps=1300, per_domain=180, positive_weight=28., coupled=True)`

All heldout tests use seed **974000**, not used by any of these training runs. `results_v74/audit_*.json` contains the full, unrounded per-suite records. The v7.3 scratch control uses `checkpoints_v73/checkpoint_734.pt`; v7.2 control uses `checkpoints_v72/checkpoint_722.pt` (zero-initialized v7.3 wrapper has exactly the same predictions).

## Scope, inference boundary

`encode_graph` in `twm_v73.world` still selects predicate-indexed adjacency matrices using the rule syntax. It provides node resources and role IDs. `LearnedGroundingEditor` uses neural soft role attention to select and combine relevant edges; it is *not* provided a precomputed row of candidate clause-truth values. The atomic membership labels used in `train.supervision` are only for an auxiliary training loss. The reference executor is absent from `twm_v74.model` and from graph inference.

The final decoder is inherited from v7.3; it applies typed delta labels with the law-supplied `amount`. This is a fixed typed decoder, **not neural discovery of general arithmetic**. No constraint repair, oracle-based fallback, or posthoc deletion of invalid effects occurs.

The engine is restricted to up to four conjunction clauses, three roles, three resource modes, and typed binary relation edits. NxN predictions are produced, so complexity remains quadratic. This version learns role mapping from random initialization but **fails to match v7.2 quality** and does not produce robust autonomous chains. See `V74_LOCAL_DEVELOPMENT.md`.
