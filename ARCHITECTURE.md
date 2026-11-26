# Architecture

Graph residual energy over complete effect subsets on a frozen v7.11 backbone.

```mermaid
flowchart TD
    A["Structured world and effect subsets"]
    B["Frozen v7.11 backbone"]
    C["Graph residual energy"]
    D["Scored subsets and rollout"]
    A --> B --> C --> D
```

## Data and model state

v7.17 checkpoints and the frozen v7.11 parent weights accompany the native synthetic evaluations.

## Implementation

[original guide](research/TWM_Agentic_JEPA_v7_17_Research/TWM_V717_Development_Report_RU.md) · [archived results](research/TWM_Agentic_JEPA_v7_17_Research/results_v717/audit_A.json) · [Model card](docs/MODEL_CARD.md)

`release.json` identifies the native directory and the exact commands executed by the launcher. The source tree contains the implementation, synthetic data or generators, historical protocols and experiment logs.
