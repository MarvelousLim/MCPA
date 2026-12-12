"""Run isolated, identical BW walks and check every scientific output."""
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def walk(exe, heat, mode):
    L, R = 36, 8192
    with tempfile.TemporaryDirectory() as root:
        cmd = [str(Path(exe).resolve()), '173', str(L), '64', '128', '1', str(heat), 'none']
        env = dict(os.environ)
        env.pop('MCPA_KERNEL', None)
        if mode != 'baseline':
            cmd += ['--kernel', mode]
        start = time.perf_counter()
        log = subprocess.check_output(cmd, env=env, text=True, cwd=root, timeout=100)
        wall = time.perf_counter() - start
        if mode == 'auto' and 'kernel=packed' not in log:
            raise ValueError('auto did not select packing on this GPU')
        output = Path(root) / 'datasets/2DBaxterWu'
        main, = output.glob('*_main.txt')
        with main.open() as f:
            rows = list(csv.DictReader(f, delimiter='\t'))
        endpoint = int(float(rows[-1]['E']))
        if endpoint != (2 if heat else -2) * L * L or int(rows[-1]['culled_replica_number']) != R:
            raise ValueError(f'wrong terminal shell {endpoint}')
        h = hashlib.sha256()
        for row in rows:
            h.update(('\t'.join(v for k,v in row.items() if not k.startswith(('gpu_', 'cuda_'))
                                and k != 'equilibrate_seconds') + '\n').encode())
        for part in ('agg_stats', 'detailed_stats'):
            path, = output.glob(f'*_{part}.txt')
            h.update(path.read_bytes())
        return [heat, mode, len(rows), endpoint, wall,
                sum(float(row['equilibrate_seconds']) for row in rows), h.hexdigest()]


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('heat mode shells endpoint wall_s equilibrate_s sha256'.split())
    for heat in (0, 1):
        for i in range(2):
            pair = [(sys.argv[1], 'baseline'), (sys.argv[2], 'auto')]
            rows = [walk(exe, heat, mode) for exe, mode in pair[::1 if i == 0 else -1]]
            if rows[0][-1] != rows[1][-1]:
                raise ValueError('output mismatch')
            writer.writerows(rows)
            sys.stdout.flush()
