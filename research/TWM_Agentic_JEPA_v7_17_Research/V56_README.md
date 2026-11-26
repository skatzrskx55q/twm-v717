# Text World Model v5.6 — neural conflict arbitration + two free variables

**Research release, 24 October 2026.** Goal governed by `docs/TWM_MANIFEST_CONCEPT_v1.0_RU.md`, approved 15 October 2026. This is *not* a finished universal world model.

## What changed from v5.5

1. `twm_v56.model.FinalFactModel` learns a final fact-level operation from neural evidence of all effect templates. It computes neural scores for adding a fact in a hypothetical absent context, and for removing it in a hypothetical present context; the learned head then chooses `preserve/add/remove`. No hardcoded `add-before-remove` precedence is used in the runtime. Historical v5.5 add/delete aliases are fixed on the tested sets.
2. `twm_v56.pair_world.PairRule` and `twm_v56.pair_inference` allow **two independently unknown entities** in a structured rule. The model evaluates possible pairs and effect address candidates using transferred neural matchers, not teacher-selected bindings. The capacity is bounded (12 entities / 96 facts / 4096 candidate atoms / 12000 candidate pairs).
3. Mixed 1- and 2-free-variable rule dispatch is available via `mixed_predict` and `mixed_rollout`. A 24-step episode with 22 true state changes was predicted exactly by three checkpoints.

## Reproducibility

From archive root, with PyTorch, NumPy and pytest installed:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/run_v56_here.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/evaluate_v56.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest tests -q

# Retraining the learned final-state arbitrator; inherited v5.5 base is frozen:
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m twm_v56.train \
  --seed 60 --steps 250 --batch 5 --eval-count 60 \
  --base checkpoints/v55_seed57_template.pt \
  --output results_v56/retrain60.json --checkpoint checkpoints/v56_retrain60.pt
```

`results_v56/seed60.json`, `seed61.json`, `seed62.json`: training traces and limited single-variable holdout. `results_v56/pair_evaluation.json`, `pair_seed62.json`: 100 previously unseen worlds × six two-variable conditions/effect families, per seed, plus law flips and relation ablation. `results_v56/heldout_uniform.json`: quicker additional disjoint-range audit across three seeds. `results_v56/pilot60.json`: initial *failed* version of final arbitration, preserved deliberately.

## Measured headline outcomes

- All 3 models: **100/100** historical same-predicate conflicts, including the two known alias failures at seeds 31,000,016 and 31,000,095.
- All 3 models: **100/100 each** on six 2-variable holdout families (600/600 per model); **74/74** discriminating law-flip pairs both sides correct.
- Dropping one relational clause's neural input reduces two-variable exact-state success from **60/60 to 15/60** on a separate check.
- All 3 models: **24/24** self-fed states in a mixed 1-/2-free-variable key-and-door episode, including **22** non-no-op ground-truth steps.
- Full historical + new regression: **819 passed, 1 xfailed** (the xfail is the intentionally preserved *v5.5* failing regression; v5.6 passes its own equivalent tests).

## Boundaries

Neither natural language nor arbitrary unseen predicates/logic, open-ended objects, latent neural state nor end-to-end training of pointers is implemented. Two-free-variable binding uses O(N²) exhaustive candidate enumeration and a frozen pretrained relational matcher. Effects are still structurally declared; Python materializes the network-chosen edits in an explicit fact set. All accuracy measurements are synthetic and bounded, not evidence of unlimited generalization.

See `V56_LOCAL_DEVELOPMENT.md` for failure analysis and architectural details.
