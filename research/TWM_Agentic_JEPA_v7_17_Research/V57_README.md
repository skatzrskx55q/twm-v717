# Text World Model v5.7 — neural sparse role binding (research)

**24 October 2026.** The product objective is defined by the unchanged approved
`docs/TWM_MANIFEST_CONCEPT_v1.0_RU.md`. This is not a universal world model.

## Main change

v5.6 constructed **all N² ordered object pairs** for rules with two free
variables. v5.7 trains a new `RoleRetriever` which scores each candidate
**individually** for each free-variable role from structural predicate,
argument-position and identity evidence. The existing `FinalFactModel` from
v5.6 then predicts whether each effect-related fact is added, removed or
preserved. No ground-truth world transitions, teacher-selected role bindings
or symbolic clause conjunctions are consulted at inference time.

Two run modes:

- **Fixed** `budget=6`: at most six entity proposals per role, at most 36 pair
  bindings, irrespective of world size. This has an intentional **recall ceiling**.
- **Adaptive** `adaptive=True`: include entities whose *neural* role logit
  exceeds zero, with minimum one candidate per role and explicit refusal when
  the number exceeds `max_per_role=16`. More robust to dense roles but not
  constant or guaranteed O(N) complexity.

Neither mode searches an arbitrary number of hidden free variables. Candidate
atom generation within selected pairs still expands declared effect signatures
and has explicit capacity limits. Retrieval computation is proportional to
entity count × fact count × number of rule clauses, not free of scaling costs.

## Verified results

Three independent retriever seeds 7/8/9 paired with inherited **frozen** v5.6
transition seeds 60/61/62 (NOT three fresh end-to-end TWM trainings):

- Fixed six: 30/30 exact states on each of six distinct relation/effect families;
  plus 30/30 on each of three larger-distractor families (180+90 cases *per* seed).
- Fixed six: 0/30 exact in an intentionally crowded 25-entity world with 12 keys
  and 12 doors; expanding to budget 12 restores 30/30 per seed.
- Adaptive: 30/30 on all eight disjoint held-out families including 87 entities
  (80 mostly disconnected distractors) and 25 densely active entities; 240/240
  per seed. Mean pairs: 2.5 for 87-entity cases, 62.9 for 25-entity cases,
  versus full cartesian search of 7569 and 625 respectively.
- 100/100 autonomous model-fed steps, 98 actual changes, per seed. A lexical
  first-six candidate baseline scores only 8/40 against 40/40 learned adaptive
  retrieval with adversarially sorted unrelated entities.
- 26/26 discriminating changed-law pairs correctly predicted on both laws per
  seed, in the fixed-k holdout audit.
- One CPU microbenchmark: 11-entity baseline v5.6 121 bindings and 15.656 ms
  median vs v5.7 fixed 36 bindings and 7.804 ms. This is one environment
  and scene, not a universal 2x speedup claim.
- Complete regression split into five groups due to timeout in the monolithic
  invocation: **937 passed, 1 xfailed** total; xfail is the preserved old v5.5
  regression. New v5.7 tests: 118 passed.

See `V57_LOCAL_DEVELOPMENT.md`, `results_v57/heldout_audit.json`,
`adaptive_audit.json`, and `extra_diagnostics.json`.

## Running from release root

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/run_v57_here.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m twm_v57.evaluate --count 30
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m twm_v57.adaptive_eval
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest tests/test_v57.py -q

# Reproduce one learned selector from scratch (the v5.6 transition is frozen):
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m twm_v57.train --seed 7 --steps 500 --checkpoint checkpoints/v57_retrain_seed7.pt --output results_v57/retrain_seed7.json
```

Requires Python, PyTorch, NumPy and pytest. CPU-only experiments.
