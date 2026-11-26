# Local development v7.5

Research branch: a trainable truth-table operator-attention scorer for compositional structured laws. The representation intentionally differs from the v7.2/v7.4 experiments; direct old/new accuracy comparisons are not meaningful.

Reproduction, exact code boundaries and evaluation commands: `twm_v75/README.md`. See `results_v75/summary.json` and `TWM_V75_Development_Report_RU.md` in the release root.

The following negative results must be preserved: 0/6 complete familiar 45-step rollouts and 0/6 complete new-witness/new-operator 90-step rollouts for BOTH models; all those rollouts terminate early because predicted numeric states violate valid bounds. The evaluator stops rather than repairing states.
