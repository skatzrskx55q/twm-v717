# TWM v7.17 — Effect Dependency Energy

[Русский](README_RU.md) · [Model card](MODEL_CARD.md) · [Releases](https://github.com/skatzrskx55q/twm-v717/releases/tag/v0.1.0-research)

> Research prerelease · 0.1.0-research · **Negative research result; parent retained**

## Overview

Graph residual energy over complete effect subsets on a frozen v7.11 backbone.

This release studies action-conditioned transitions in structured synthetic worlds. It predicts changes to the represented world state from the evidence specified by the native protocol. It can be used for controlled ablations and replication of transition or rollout experiments.

## Architecture

```mermaid
flowchart TD
    A["Structured world and effect subsets"]
    B["Frozen v7.11 backbone"]
    C["Graph residual energy"]
    D["Scored subsets and rollout"]
    A --> B --> C --> D
```

Full implementation and data flow are linked in [ARCHITECTURE.md](ARCHITECTURE.md).

## Historical benchmarks

Results come from the archived synthetic protocol. The [full benchmark record](BENCHMARKS.md) links the underlying artifacts.

| Experiment | Result | Reference |
|---|---:|---|
| Scrambled exact H90, both audits | 0/5 every new checkpoint | — |
| Familiar exact H90, seed 871, A/B | 2/5 · 3/5 | 5/5 v7.11 |

## Quick start

Linux x86-64 CPU, Python 3.13, and at least 1 GiB working space plus dependency space. [Installation and ZIP instructions](QUICKSTART.md).

```bash
git clone https://github.com/skatzrskx55q/twm-v717.git
cd twm-v717
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify_integrity.py
python run.py check
python run.py --keep ../twm-v717-demo demo
```

Runs native v7.17 evaluation on synthetic worlds using archived checkpoints.

## Training and reproduction

Train the graph residual on the v7.11 backbone using the native development protocol.

```bash
python run.py --keep ../twm-v717-training native -- -m twm_v717.train --seed 871
```

[Original guide](research/TWM_Agentic_JEPA_v7_17_Research/TWM_V717_Development_Report_RU.md) · [Reproduction guide](docs/REPRODUCTION.md)

## Data and repository layout

v7.17 checkpoints and the frozen v7.11 parent weights accompany the native synthetic evaluations.

Archived data, source, checkpoints and metrics are inside `research/`. The root launcher copies the native tree before execution. `research_manifest.json` lists original SHA-256 hashes and `validation/` contains archived and release-time checks.

## Validation and limitations

`check` **PASS** · `demo` **PASS**. Selected checks exercise the documented native entry points. [Logs and environment](validation/linux-cpu.md).

Graph correction did not establish better transfer; v7.11 remains the useful control.

## TWM Research Series

[twm-v711](https://github.com/skatzrskx55q/twm-v711) · [twm-v75](https://github.com/skatzrskx55q/twm-v75) · [Series index](SERIES.md)

## License and citation

TWM-owned material uses [MIT](LICENSE). [Licensing and attribution](LICENSE_NOTICE.md) records source notices. Cite the research release with [CITATION.cff](CITATION.cff) and identify the archived benchmark and seed used.
