# Pipeline — replication package

One command, from `pipeline/`:

```bash
./run_pipeline.sh          # or: powershell -File run_pipeline.ps1
```

Equivalently, `python 00_run_all.py` from `../code`. It needs the released
per-instance arrays in the replication package's `inputs/` directory; the
standalone copy is `rep package MLWA 0802`. Roughly two minutes, no API key, no access
to the proprietary shipment panel.

## Stages

| # | Script | Reads | Writes |
|---|--------|-------|--------|
| 04b | `04b_calibrate_llm.py` | `strict_parity_holdout_scores_v8.npz`, `strict_parity_oot_v8.npz` | `inputs/llm_calibrated_holdout_scores.npz`, `outputs/llm_calibration_summary.json`, `tables/tableG1a_llm_calibration.csv` |
| 04c | `04c_extraction_regression.py` | `llm_row_data_v8_holdout_deid.json`, holdout scores | `tables/table4_extraction_regression.csv`, `outputs/extraction_regression.json` |
| 06 | `06_regen_tables.py` | holdout + OOT scores, `hold_carrier_train_count.npy`, `oot_depart_order.npy` | Tables 3, 5, 6, 7, 8, D1, E1, F1, N1 as CSV; detail JSON for 6, 7, 8 |
| 05 | `05_regen_figures.py` | holdout + OOT scores, calibrated scores, `oot_depart_order.npy` | `figures/Figure 1.png` … `Figure 7.png`, plus supplement `Figure K1.png`–`K3.png` and `Figure M1.png` |
| 10 | `10_binary_prompt_audit.py` | `gpt4o_a1_*.json`, `gpt4o_g1_oot_paired_scores.json`, A1 sample labels | `tables/tableN4_binary_vs_numeric.csv`, `outputs/binary_prompt_audit.json` |
| 11 | `11_supplement_tables.py` | calibration summary, chronological artefacts, OOT day index | Tables G1a, M1, N2, N3 as CSV; `outputs/supplement_tables.json` |
| 14 | `14_claude_audit.py` | evaluation-fold Claude scores + calibration | Table G1a (Claude rows) as CSV; `outputs/claude_audit.json` |
| 15 | `15_factorial_audit.py` | prompt-factorial scores | Tables L1a, L1b (support/cost) as CSV; `outputs/factorial_audit.json` |

The manuscript and supplement are in the package's `paper/` directory;
rerunning the stages above regenerates the `tables/` and `figures/` they cite.

## Not shipped

The data-preparation and LLM-scoring stages that build the released arrays from the
raw shipment panel are not included. The panel is proprietary, and those stages
require it (and, for scoring, an API key). The `inputs/` arrays shipped here are
their output, so every stage above runs from them with no API key and no access to
the panel.

## Figures

`05_regen_figures.py` writes each figure under its manuscript number: `Figure 1.png`
through `Figure 7.png` for the main text, and `Figure K1.png`, `Figure K2.png`,
`Figure K3.png`, `Figure M1.png` for the supplement. Supplement Figures K2 and K3
are static schematics with no data behind them.
