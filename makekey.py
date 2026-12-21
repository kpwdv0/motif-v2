import csv
import json
import random
import sys

# writes the study key once: for each code which label is our model and which system goes first.
# trained goes first for exactly half, and A is ours for about half, so neither the label nor the order gives it away
# python makekey.py <out.json> <codes.csv or codes...>

out, rest = sys.argv[1], sys.argv[2:]
if len(rest) == 1 and rest[0].endswith(".csv"):
    codes = [r["code"] for r in csv.DictReader(open(rest[0])) if r["code"]]
else:
    codes = rest
n = len(codes)
rows = list(zip(([True, False] * n)[:n], (["trained", "base", "base", "trained"] * n)[:n]))
random.Random(2026).shuffle(rows)
key = {}
for c, (tf, a) in zip(codes, rows):
    b = "base" if a == "trained" else "trained"
    key[c] = {"A": a, "B": b, "first": "A" if (a == "trained") == tf else "B"}
with open(out, "w") as f:
    json.dump(key, f, indent=1)
print(n, "codes,", sum(k[k["first"]] == "trained" for k in key.values()), "with ours first,", sum(k["A"] == "trained" for k in key.values()), "with ours as A")
