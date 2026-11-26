# TWM v6.6 Research — neural uncertainty and long-rollout ablations

**Research status, not a production-ready world model.** The owner-approved `TWM_MANIFEST_CONCEPT_v1.0_RU` remains authoritative. This release does not change its goal, past checkpoints, or previous source files.

## What is new

- `twm_v66/train.py`: three **training-time** experiments for jointly learned admissibility, numeric and relational transitions. Targets: model-visited 30-step states, positive/negative resource boundaries, counterfactual laws. Numeric soft feasibility is a differentiable penalty during **training**, never a clipping rule in inference.
- `twm_v66/ensemble.py`: optional **two-model neural ensemble**, provided as diagnostic baseline, not as proof of a single-model solution.
- `twm_v66/confidence.py`: a **pure inference** learned error-risk score wrapper, which returns the **unaltered** neural next state. No oracle is imported by this module, and no errors are repaired.
- `twm_v66/confidence_fit.py`: supervised error-risk training (the oracle is accessible **only here and to offline evaluators**).
- `twm_v66/risk_audit.py`, `trajectory_risk.py`, `audit.py`: heldout risk-coverage, 90-step model-state risk, and same-world prediction comparisons.
- Three transition checkpoints `joint_onpolicy_seed661.pt`, `joint_onpolicy_frozen_seed662.pt`, `joint_onpolicy_distill_seed664.pt`, and one risk-head checkpoint `risk_seed666.pt`.

## Decision

**Do not promote any new v6.6 transition checkpoint over v6.5.** On fresh long trajectories none shows a robust improvement: 20×90 episodes (seed 2070001) give `2/20` full episodes for v6.5 seed654 and `1/20` for v6.6 distill664. These are separate from development and the first heldout cohort.

The **risk head** gives a distinct verified capability: on unseen resource-boundary worlds, risk AUROC was `0.823` on v6.5 seed654 (29 actual errors/300) and `0.875` on seed655 (38/300). In the bottom 80% of risk-ranked predictions, error rates were `10/240` and `11/240`, respectively. On 24 heldout 90-step model-state trajectories, local transition-error AUROC was `0.927` (45 errors in 1,883 evaluated transitions; 3 in the lowest-risk 80%). These are not globally calibrated probabilities, guarantees or corrected forecasts.

A large six-model full evaluation exceeded a run-time limit after four models. It is **not** counted as a completed audit. A smaller identical heldout suite completed for all six variants; see `results_v66/heldout_all_models.json`. Additional heldout long trajectories are in `results_v66/extra_90step.json`.

## Reproduction

From this release root, with Python, torch, numpy, pytest and CPU:

```bash
OMP_NUM_THREADS=1 python -m twm_v66.train --seed 661 --model-states 400 --boundary 250 --ordinary 250 --paired 160 --epochs 2
OMP_NUM_THREADS=1 python -m twm_v66.train --seed 662 --model-states 650 --boundary 350 --ordinary 350 --paired 240 --epochs 3 --freeze-arithmetic
OMP_NUM_THREADS=1 python -m twm_v66.train --seed 664 --parent checkpoints_v65/joint_mixed_seed655.pt --model-states 650 --boundary 350 --ordinary 350 --paired 240 --epochs 3 --distill 0.6
OMP_NUM_THREADS=1 python -m twm_v66.confidence_fit --model checkpoints_v65/joint_mixed_seed654.pt --seed 666 --epochs 120
OMP_NUM_THREADS=1 python -m twm_v66.risk_audit
OMP_NUM_THREADS=1 python -m twm_v66.trajectory_risk
OMP_NUM_THREADS=1 python -m pytest -q tests/test_v66.py tests/test_v65.py
```

The score-only API is `twm_v66.confidence.neural_forecast_with_risk(model, world, action, law, estimator)`, and returns `{'world': <raw neural world>, 'error_risk_score': <float>}`. Neither the score nor the test evaluator changes the world. Risk-head model should be loaded using `load_risk('checkpoints_v66/risk_seed666.pt')`.

See `V66_LOCAL_DEVELOPMENT.md` for complete quantitative results, unsuccessful variants, immutable-history check and regression methodology.
