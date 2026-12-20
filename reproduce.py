"""Rebuild every number and figure of the paper from the included UCI archive, then check the result.

    python reproduce.py

Steps: run (cohort, split, 15 models) -> evaluate (capture, list changes, intervals) -> checks (post hoc analyses)
-> baselines (shuffled-field, seed and resample baselines, one discharge per patient, 20 further splits)
-> figures -> review_csv (spreadsheet export) -> verify (comparison with expected/ and with the paper's tables).
"""
from pathlib import Path
import os, sys, subprocess, time
os.chdir(Path(__file__).resolve().parent)
os.environ['MPLBACKEND'] = 'Agg'
if sys.flags.optimize: raise RuntimeError('Use Python without -O: the scripts rely on assert statements')
t0 = time.time()
for name in ['run', 'evaluate', 'checks', 'baselines', 'figures', 'review_csv', 'verify']:
    print(f'=== {name}.py  (t = {time.time() - t0:.0f} s)', flush=True)
    subprocess.run([sys.executable, name + '.py'], check=True)
print(f'Finished in {(time.time() - t0) / 60:.1f} minutes. Tables: results/. Figures: figures/.')
