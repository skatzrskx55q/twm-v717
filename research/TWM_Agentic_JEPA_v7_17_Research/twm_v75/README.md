# TWM v7.5 — Compositional truth-table laws (research)

**Research prototype; not a universal Text World Model.** This branch is independent of the previously trained v7.2/v7.4 checkpoints. Earlier files stay byte-for-byte unchanged.

## New idea

A law is a nested binary expression tree; each binary operator is described by a **four-bit truth table**, ordered `00, 01, 10, 11`. The neural `gate_attention` learns to select a relevant entry from that table. It is not given a hardcoded `AND`, `OR`, `NAND`, or `XOR` function. The four unseen tables `(1,1,1,0)`, `(1,0,0,0)`, `(1,0,0,1)`, `(0,0,1,0)` are absent from training and appear in heldout tests. A deeper expression and a fourth role `w` (an existential witness) are also held out.

**Important implementation boundaries:**
- `encode()` programmatically enumerates `(u,v,w)` candidates, resolves the roles of each *atomic* predicate and returns raw graph-fact membership. This is structured syntax infrastructure, **not learned grounding**.
- Recursion over the parsed expression is fixed syntax handling, while operator evaluation is a *learned attention-weighted* reading of an explicit table. Selection-index supervision is provided during training only.
- Exact target selection is facilitated by two explicit selector facts (`targetU`, `targetV`). The algorithm does not discover targets purely from arbitrary prose or interactions.
- The predictor learns expression truth, numerical legality and action acceptance; the **typed effect decoder** performs the prescribed `transfer`/`consume`/`produce` arithmetic of the stated amount and writes relational add/remove effects. It does not use reference logic or clamp illegal predictions. Multiple predicted witnesses are de-duplicated per edited `(u,v)` pair.
- Without the truth table being supplied in the law, the model has no learned understanding of the meaning of an unknown named operator. Compositionality on this narrow grammar does not constitute zero-shot discovery of a new physical law.
- Enumerating candidate witness triples is `O(N³)`; the evaluation is not a scalable graph reasoning system.

## Reproduction

From the extracted ZIP root, install PyTorch, NumPy and pytest and run:

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m twm_v75.evaluate --checkpoint checkpoints_v75/checkpoint_751.pt --seed 97500 --n 80 --episodes 6 --out results_v75/recheck_751.json
python -m twm_v75.evaluate --checkpoint checkpoints_v75/checkpoint_752.pt --seed 97500 --n 80 --episodes 6 --out results_v75/recheck_752.json
python -m pytest -q tests/test_v75.py
```

To train from random weights:

```bash
python -m twm_v75.train --seed 751 --steps 800 --worlds 350 --out /tmp/twm_v75_new
python -m twm_v75.train --seed 752 --steps 1800 --worlds 650 --out /tmp/twm_v75_new
```

Use different `--seed` and output directory for a genuinely new run. Heldout evaluation uses separate deterministic generation seeds; no heldout truth-table definitions enter training. Checkpoints, training logs, negative controls and complete rollout summaries reside in `checkpoints_v75/` and `results_v75/`.

### Common pitfall

Executing `pytest` without specifying `tests/` also collects the archived `original_agentic_jepa/` upstream test folder, which depends on an optional `transformers` installation and is outside the TWM regression. To execute the actual historical suite, use `python -m pytest -q tests`.
