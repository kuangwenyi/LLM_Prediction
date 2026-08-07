#!/usr/bin/env python3
"""00_run_all: the single script that reproduces every reported result.

    python 00_run_all.py

No arguments, no API key, no access to the proprietary shipment data.  Roughly
four minutes on a laptop.  Every table, figure and number in the manuscript and
the online supplement is regenerated from the released per-instance prediction
arrays in ../inputs, and the final stage verifies each reported number against
the artefact that was just written.

Stages
  04b  calibrate the prompted-LLM scores (isotonic, Platt, Beta; cross-fitted)
  04c  extraction regression behind main-text Table 4
  06   main-text Tables 3, 5, 6, 7, 8 and supplement Tables D1, E1, F1, N1
  05   every figure in the manuscript and the supplement
  10   binary-with-confidence (A1) versus numeric (G1) audit, Table N4
  11   supplement Tables M1, N2, N3
  14   Claude cross-family check, Tables G1a, G1b and G2
  15   prompt-factorial support and cost, Tables L1a and L1b
  13   verify every reported number against the regenerated artefacts

Stage 13 exits non-zero if any manuscript value disagrees with the pipeline, and
prints the section or table to edit together with the value to put there.  Run it
on its own with `python 13_verify.py`, or list its claim table with
`python 13_verify.py --list`.

The raw shipment panel is proprietary and is not shipped with this package, and
neither are the data-preparation stages that build these arrays from it.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

STAGES = [
    ('04b_calibrate_llm.py', 'LLM calibration (isotonic, Platt, Beta)'),
    ('04c_extraction_regression.py', 'extraction regression behind Table 4'),
    ('06_regen_tables.py', 'main-text and supplement tables'),
    ('05_regen_figures.py', 'figures'),
    ('10_binary_prompt_audit.py', 'binary vs numeric prompt audit (Table N4)'),
    ('11_supplement_tables.py', 'supplement Tables M1, N2, N3'),
    ('14_claude_audit.py',
     'Claude cross-family check on the evaluation fold (Tables G1a, G1b, G2)'),
    ('15_factorial_audit.py', 'prompt factorial support and cost (Tables L1a, L1b)'),
    ('13_verify.py', 'verify every reported number against the regenerated artefacts'),
]


def main():
    t0 = time.time()
    width = max(len(n) for n, _ in STAGES)
    failures = []
    for script, label in STAGES:
        print(f'\n=== {script:<{width}}  {label} ' + '=' * 6, flush=True)
        r = subprocess.run([sys.executable, script], cwd=HERE)
        if r.returncode != 0:
            failures.append(script)
            print(f'\n[abort] {script} failed with exit code {r.returncode}')
            return r.returncode
    dt = time.time() - t0
    print('\n' + '=' * 72)
    print(f'All stages completed in {dt:.0f}s.')
    print('Regenerated tables (tables/) and figures (figures/) reproduce the values')
    print('reported in:')
    print('  paper/MLWA_Paper_0804_Clean.docx')
    print('  paper/MLWA_Online_Supplement_0804_Clean.docx')
    return 0


if __name__ == '__main__':
    sys.exit(main())
