from collections import defaultdict
import csv, sys
from statistics import median
from pathlib import Path
data=defaultdict(list)
path=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('samples.csv')
with path.open() as f:
    for row in csv.DictReader(f):
        key=tuple(int(row[k]) for k in ('R','L','sweeps','heat','group'))
        data[key].append((float(row['reference_ms']),float(row['auto_ms'])))
assert len(data)==66 and all(len(v)==3 for v in data.values())
print('R L sweeps group reference_cooling_ms auto_cooling_ms cooling_ratio heating_ratio')
for k,v in data.items():
    if len(v)!=3 or k[3]: continue
    heat=data.get((*k[:3],1,k[4]),[])
    if len(heat)!=3:continue
    def times(p):return [median(x) for x in zip(*p)]
    a,b=times(v)
    c,d=times(heat)
    print(*k[:3],k[4],f'{a:.4f} {b:.4f} {a/b:.2f} {c/d:.2f}')
