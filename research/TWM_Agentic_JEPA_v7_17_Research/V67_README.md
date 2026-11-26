# TWM v6.7 Research — Coupled Transition Residual (NEGATIVE result)

**Status:** completed reproducible diagnostic experiment; **NOT promoted** to the canonical predictor.

The approved owner manifesto v1.0 remains unchanged. We still study a neural world-model, not a hidden rule executor.

## Why
v6.6 showed that training extra epochs or separate heads failed to stabilize 90-step autonomous episodes. v6.7 tests a narrower question: can a learned shared context *jointly* adjust the outcome, resource edits and relation edits of the already capable v6.5 model?

## Modules
- `twm_v67/model.py`: `CoupledTransition`, a frozen v6.5 backbone and three jointly supervised residual heads with one learned world context. Residual outputs initialize at zero.
- `twm_v67/inference.py`: neural state prediction; no gold physics, no stock clipping; follows the same learned-outcome gating convention as v6.5.
- `twm_v67/train.py`: training on normal worlds, paired relation laws, boundary conditions and model-generated states. Gold simulator used **only** for training labels.
- `twm_v67/evaluate.py`: common, disjoint-seed evaluation against saved v6.5 baselines.
- `twm_v67/diagnostics.py`: first-error type analysis.
- `twm_v67/ablations.py`: post-hoc ablation of three learned residual outputs, **diagnostic only**, not an independent heldout model selection.
- `tests/test_v67.py`: regression, permutation invariance, oracle absence, checkpoint reload and baseline equality at initialization.

## Reproduction
```bash
# From the repository root with numpy / torch / pytest installed
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python -m twm_v67.train --seed 671 --parent checkpoints_v65/joint_mixed_seed654.pt --ordinary 300 --pairs 90 --boundary 220 --onpolicy 300 --epochs 2
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python -m twm_v67.train --seed 672 --parent checkpoints_v65/joint_mixed_seed655.pt --ordinary 300 --pairs 90 --boundary 220 --onpolicy 300 --epochs 2
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python -m twm_v67.evaluate checkpoints_v67/coupled_seed671.pt checkpoints_v67/coupled_seed672.pt
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python -m twm_v67.diagnostics
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python -m twm_v67.ablations
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. pytest -q tests/test_v67.py
```
The `teacher` imports occur only in training/evaluation and diagnostics; runtime inference does not call it. The learned residual modifies logits, not gold states. World representation remains explicit with four fixed relation effect modes, and candidate relations are still scanned as `3×N²`.

## Independent audit
`results_v67/heldout_audit.json` evaluates the same 160 ordinary, 75 larger, 75 amount-six, 100 boundary, and 160 four-mode cases per model. Each model additionally receives 12×45 and 8×90 autonomous actions. Tests are on seeds reserved strictly outside the training/dev intervals.

| Model | Ordinary | Larger | Amount 6 | Boundaries | Four-mode | Full 45 | Full 90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v6.5 seed654 | 157/160 | 73/75 | 74/75 | 91/100 | 158/160 | 3/12 | 0/8 |
| v6.5 seed655 | 157/160 | 72/75 | 74/75 | 93/100 | 157/160 | 3/12 | 0/8 |
| v6.7 seed671 | 157/160 | 73/75 | 74/75 | 91/100 | 157/160 | 2/12 | 0/8 |
| v6.7 seed672 | 155/160 | 70/75 | 74/75 | 91/100 | 155/160 | 0/12 | 0/8 |

**Negative result:** joint residuals do not improve autonomy and can substantially degrade it, while one-step scores stay high. Keep canonical v6.5 weights.

Post-hoc ablation turning off only the *edge* residual restores most v6.5 performance, whereas disabling only sign or event residual has little effect. On a distinct 30×45 diagnostic set, first errors were predominantly relational. This is evidence for where the failure occurs, not proof of why the network made those errors.

## Test status
New v6.7 tests: 9 passed. Recent and integration suite (`v6.0–v6.7`, release integration, system and stress): 92 passed total. **Complete full-history regression: 1054 passed, 1 expected xfail in 81.27 seconds.** Earlier attempts to execute the full suite in a single invocation hit a command execution limit, but the same suite subsequently completed; see `logs_v67/regression_all.log`.

## Next direction
Investigate sparse, object-identity-aware edit consistency and preservation at the level of fact slots, not simply another global shared context. Restrict changes to learned mechanisms; a symbolic runtime "repair" would violate the manifesto.
