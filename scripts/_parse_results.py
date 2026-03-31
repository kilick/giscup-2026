"""Parse GIS Cup solver Unicode table output into TSV rows.

Usage: echo "$solver_output" | python3 _parse_results.py <dataset_name> <elapsed_s> <output.tsv>

Appends one TSV row per sub-problem result line found in the input.
"""

import sys
import re

name = sys.argv[1]
elapsed = sys.argv[2]
outfile = sys.argv[3]

for line in sys.stdin:
    # Match '=0.3 k=50' (avoids encoding issues with the tau character)
    m = re.search(r"=([0-9.]+)\s+k=(\d+)", line)
    if not m:
        continue
    # Match 'N/Total (pct%)'
    frac = re.search(r"(\d+)/(\d+)\s+\(([0-9.]+)%\)", line)
    if not frac:
        continue

    tau, k = m.group(1), m.group(2)
    total, pct = frac.group(2), frac.group(3)

    # Split on box-drawing ║ (U+2551) to extract greedy/final columns
    parts = re.split("\u2551", line)
    greedy = parts[3].strip() if len(parts) > 3 else ""
    final_col = parts[4].strip() if len(parts) > 4 else ""

    # Skip lines where greedy/final are not numeric (e.g., periodic status lines)
    if not greedy.isdigit() or not final_col.isdigit():
        continue

    with open(outfile, "a") as f:
        f.write(f"{name}\t{tau}\t{k}\t{greedy}\t{final_col}\t{total}\t{pct}\t{elapsed}\n")
