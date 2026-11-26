# Reproducibility

1. Install the pinned Python dependencies using [QUICKSTART.md](QUICKSTART.md).
2. Verify the source SHA-256 manifest with `python verify_integrity.py`.
3. Run the frozen native check. The historical command is `python -m pytest -q -p no:cacheprovider tests/test_v717.py`.
4. Run `python run.py --keep ../twm-v717-repro demo` to retain outputs and compare them against [archived results](research/TWM_Agentic_JEPA_v7_17_Research/results_v717/audit_A.json). The direct native demo command is `python -m twm_v717.evaluate --seed 9171000 --episodes 5 --statics 12 --out results_v717/reproduced_A.json`.

## Training or calibration

Train the graph residual on the v7.11 backbone using the native development protocol.

```bash
python run.py --keep ../twm-v717-training native -- -m twm_v717.train --seed 871
```

[original guide](research/TWM_Agentic_JEPA_v7_17_Research/TWM_V717_Development_Report_RU.md) · [Original release guide](docs/REPRODUCTION.md) · [Release validation](validation/linux-cpu.md)
