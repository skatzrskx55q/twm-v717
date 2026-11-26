# TWM v7.7 — Neural multi-effect proposals

The v7.7 experimental module predicts **several simultaneous typed effects** from multiple structured laws, unlike v7.6's single-winner predictor. `twm_v77/world.py` contains training/test-only oracle definitions; `twm_v77/inference.py` never accesses that oracle. The neural model learns a *set of accepted proposals*. Opposing relation writes are diagnosed, not silently corrected, and resource quantities are never clamped.

Do not interpret this as a general-purpose physics model. The teacher uses an intentionally narrow priority-ordered greedy compatibility policy and declares effect types, amounts and target fact predicates. Inference has a typed write-back decoder. The strongest model only achieved **316/540 complete states** and **zero of ten** complete 45- and 90-step histories in the principal audit.

Checkpoints 771/772: neural shared-message set selector; 773/774: learned pairwise inhibition (774 was biased toward conflict training and got worse on opposed relation cases). See `TWM_V77_Development_Report_RU.md` and `results_v77/summary.json` for metrics and reproducible commands.
