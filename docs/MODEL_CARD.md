# Model card — TWM v7.17 — Effect Dependency Energy

## Intended use
Controlled synthetic world-dynamics research, reproduction, ablation and extensions. Not validated for real-world forecasts, production automation, robotics, financial or safety decisions.

## Design
Graph residual energy over complete effect subsets on a frozen v7.11 backbone.

## Evaluation
All new checkpoints: 0/5 exact scrambled H90 in both audits; seed 871 familiar H90 2/5 and 3/5 vs parent 5/5.

## Known limitations
Graph correction did not establish better transfer; v7.11 remains the useful control.

## Data and weights
v7.17 checkpoints and the frozen v7.11 parent weights accompany the native synthetic evaluations.

The original protocols define split, features and seeds. See the [release validation](../validation/linux-cpu.md).

## Technical entry points
[twm_v717/](../research/TWM_Agentic_JEPA_v7_17_Research/twm_v717/) | [checkpoints_v717/](../research/TWM_Agentic_JEPA_v7_17_Research/checkpoints_v717/) | [results_v717/audit_A.json](../research/TWM_Agentic_JEPA_v7_17_Research/results_v717/audit_A.json) | [TWM_V717_Development_Report_RU.md](../research/TWM_Agentic_JEPA_v7_17_Research/TWM_V717_Development_Report_RU.md)

## Evidence status
Historical status: Negative research result; parent retained. Fresh selected check: PASS. See `../validation/current_check.log`. Only the documented research environment is evaluated; there is no warranty of generalization.
