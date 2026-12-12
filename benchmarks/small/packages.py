"""Compare the same eight seeds in separate processes and in a package."""
import csv
import sys
from profile_walk import CASES, launch

writer = None
for case in CASES[:3]:
    for i in range(3):
        pair = {}
        for batch in (False, True) if i % 2 == 0 else (True, False):
            result = launch(sys.argv[1], case, count=8, batch=batch)
            pair[batch] = result["digest"]
            result["round"] = i
            if writer is None:
                writer = csv.DictWriter(sys.stdout, result, lineterminator="\n")
                writer.writeheader()
            writer.writerow(result)
            sys.stdout.flush()
        if pair[False] != pair[True]:
            raise ValueError(f"package output mismatch: {case}")
