# JPEG reference alignment in the presence of natural motion

This is the companion archive for the added natural-motion validation, controlled wide-band diagnostics, and crop-external boundary tests in “Reducing Rank Reversals in Super-Resolution Evaluation via Reference Alignment with JPEG Quantization Intervals”.

## Recalculate

Extract this ZIP, open a terminal in the extracted directory, and use Python 3.11 or newer.

```sh
python -m pip install -r requirements.txt
python verify_natural_motion.py
python verify_development.py
python verify_exterior.py --output exterior_verified.json
python render_exterior_tables.py exterior_verified.json exterior_tables
```

All three verification entry points run on the CPU and accept `--output PATH` to save their respective summaries. Run them with Python's assertions enabled.

- `verify_natural_motion.py` checks archive hashes and recomputes residual bounds, strict target orders, reversals, ties, and site- or image-paired inference from archived scores and actions. It verifies 90 primary video conditions, 63 camera-trap conditions, 36 additional video conditions (one perimeter site and three recrops), 1,440 first-batch DIV2K conditions, and 160 independent DIV2K width conditions. It checks the archived magnitude and held-out JPEG decisions.
- `verify_development.py` reconstructs the five CLIC development folds, refits both rules, and verifies the fold-external actions and paired statistics on 2,500 conditions. The `clic_*.json` files contain its inputs and expected outputs.
- `verify_exterior.py` checks 541 source-bound records and reconstructs the crop-external decisions, independent geometry classifications, stable SHAFE orders, and paired results. The archive covers 360 retrospective crops (1,884 trials, of which 133 have newly scored changed actions), two prospective sites, and 20 intervention sites including the two prospective sites. It verifies the quadrant and direction variants. The expected result is `exterior_recalculated.json`.
- `render_exterior_tables.py` uses the recalculated JSON to generate the seven LaTeX table fragments for Tables S10–S16. They match the files in the LaTeX source ZIP.
- `exterior/inventory.json` records hashes for the evidence tree. Under `exterior/static_background/`, the protocol records document the crop-external matcher and the decision rules.
- `derived.json` stores the replay inputs, locked analysis plan, case actions, cached scores, and reported outcomes. `provenance.json` stores the public-source receipts, screening and admission records, geometry checks, and execution locks. `SHA256.json` lists SHA-256 hashes for the packaged files.
- `recalculate.py` and `verify_replay.py` are the archived helper modules. Use the verification entry points above for this scoped package.

The executable verification starts at the archived measurements. Recreating the input pixels and rescoring requires the cited source assets, SR and metric weights, and the original numerical environment. The primary UGC and CLIC runs and estimator code are available at https://github.com/hoseamuyi-bit/jpeg-reference-alignment-sr.

