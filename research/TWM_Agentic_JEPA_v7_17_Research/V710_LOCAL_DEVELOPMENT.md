# v7.10 — local research log

1. Restored the v7.9 release unchanged. Built new `twm_v710/` modules.
2. Implemented grouping of declared relation writes by `(predicate,u,v)`;
   produces per-subset raw counts/directions/priority features with no
   `truth()` or `numeric_legal()` calls.
3. Built a frozen v7.9 neural parent and a trainable joint resource/relation
   residual scorer. Inference is isolated from teacher training module.
4. Trained independent seeds 801 and 802, and ablation 803 without relation
   content. Saved validation results and all checkpoints.
5. Completed two matched held-out audits for all 3 checkpoints. First seed
   improves exact state on both; second improves one-step accuracy but fails to
   improve autonomous completed episodes. Relation ablation cannot recover
   contradiction handling.
6. Evaluated resource-invalid and opposite-write diagnostics independently,
   and counted actual world-changing reference transitions in 45/90-step runs.
7. Ran all disjoint `tests/` groups: 1215 passed and 1 existing expected xfail.
8. Preserved all previous release members byte-for-byte. See SHA256 manifest.

Negative results are data: no robust advance in autonomous 90-step episodes;
held-out new quantities remain comparatively weak; variable-size generalization
is limited; energy search is exhaustive and capped at 8 proposals.
