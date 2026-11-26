# TWM v6.8 — address-local relational preservation research

**Status: completed, negative result.** This branch is **not** promoted over the v6.5 mixed checkpoint. Conceptual TWM manifesto v1.0 (2026-10-15) remains unchanged.

## What was tested

- `twm_v68.model.LocalFactTransition`: freezes a saved v6.5 `JointTransition`, then applies a small trainable, address-local **neural logit residual** to each relation candidate's `preserve/add/remove` logits.
- The neural residual can inspect learned embeddings of both endpoint objects, the current fact/roles/law representation, and inherited neural logits. No symbolic effect is used to choose a relation outcome.
- `twm_v68.train`: ordinary worlds + counterfactual rule pairs + boundary samples + model-visited states. Trains a local relation classifier with a preservation penalty.
- `twm_v68.hard_mining`: separate experiment mined rare relation failures for supervised correction. Reference physics is only used in training examples.
- `twm_v68.inference`: delegates full state decoding to the same `twm_v63.inference` used by v6.5, now with a different neural `edge_logits` method. No oracle, stock clipping, or post-hoc semantic fixing.

## Outcome

**No reliable improvement.** On a reserved 330-case suite:

| Model | Baseline exact | Model exact | Changed predictions | Corrected baseline errors | Regressions |
|---|---:|---:|---:|---:|---:|
| seed 681 (v6.5/654 parent) | 320 | 320 | 0 | 0 | 0 |
| seed 682 (v6.5/655 parent) | 322 | 321 | 1 | 0 | 1 |
| hard-mining 683 (v6.5/654 parent) | 320 | 320 | 1 | 0 | 0 |

45-step autonomous histories, matching 12 seeds: parent 654 **6/12**, learned 681 **6/12**; parent 655 **4/12**, learned 682 **5/12**. The latter narrow gain does **not** generalize to 90-step runs: parent 655 **2/8**, learned 682 **1/8**. Parent 654 and model 681 are both **0/8** at 90 steps.

Models were selected on separate development cases (not the heldout suites). All results and training logs are retained; the unfinished monolithic pytest/audit runs are **not** counted as passes.

## Test status

All **1067 passed, 1 expected xfail** from four non-overlapping groups: early 290, middle 554+1 xfail, recent 94, special 129. New v6.8 tests: 13/13. Equivalent unchanged runtime, permutation equivariance, checkpoint reload and no oracle in inference tested.

## Reproduction

Run from project root with `PYTHONPATH=.` and ideally `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`:

```bash
python -m twm_v68.train --seed 681 --parent checkpoints_v65/joint_mixed_seed654.pt
python -m twm_v68.train --seed 682 --parent checkpoints_v65/joint_mixed_seed655.pt
python -m twm_v68.hard_mining --seed 683
pytest -q tests/test_v68.py
```

Metrics: `results_v68/paired_diagnostic.json`, `results_v68/hard_heldout.json`, `results_v68/fresh_audit.json` (the fourth model did not complete in this initially timed-out run), `results_v68/long_682.json`. A complete 330-case paired diagnostic was separately run for both ordinary variants and the hard-mined variant.

**Recommendation:** keep v6.5 checkpoint 654/655 as research baselines; use v6.6 RiskHead diagnostically. Next work should directly study sequence-level causal credit assignment and temporal coherence, rather than merely adding more locally supervised edge corrections within the fixed v6.3/v6.5 task grammar.
