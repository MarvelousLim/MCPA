"""Verify matching results and print local v1 timing ratios."""
import csv
import json
from pathlib import Path
from statistics import median

base = Path(__file__).parent
rows = [json.loads(s) for s in (base / 'kernels.jsonl').read_text().splitlines()]
if len(rows) != 28:
    raise ValueError('expected 14 kernel pairs')
for a, b in zip(rows[::2], rows[1::2]):
    keys = ('preset', 'regime', 'direction', 'threads', 'acceptance', 'L', 'R', 'n_steps')
    if a['variant'] != 'reference' or b['variant'] != 'candidate' or any(a[k] != b[k] for k in keys):
        raise ValueError('unpaired samples')
    print(a['preset'], a['direction'], a['regime'],
          round(a['kernel_ms_median'] / b['kernel_ms_median'], 2))
with (base / 'walks.csv').open() as f:
    walks = list(csv.DictReader(f))
for heat in ('0', '1'):
    group = [r for r in walks if r['heat'] == heat]
    if (len(group) != 4 or len({r['sha256'] for r in group}) != 1
            or any(int(r['endpoint']) != (2592 if heat == '1' else -2592) for r in group)):
        raise ValueError('walk mismatch')
    for field in ('wall_s', 'equilibrate_s'):
        a, b = [median(float(r[field]) for r in group if r['mode'] == mode)
                for mode in ('baseline', 'auto')]
        print('heat', heat, field, round(a, 3), round(b, 3), round(a / b, 2))
