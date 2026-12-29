"""Recompute the headline quantities from archived evidence. Run with Python 3.10+."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O to enable the checks.")

def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))

for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    checksum, filename = line.split("  ", 1)
    assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == checksum, filename

from collections import Counter

data = rows("episodes.csv")
caps = rows("checkpoints.csv")
assert len(data) == 2800 and len(caps) == 7
starts = None
packages = {}
for checkpoint in caps:
    stage = checkpoint["stage_T"]
    subset = [r for r in data if r["stage_T"] == stage]
    assert len(subset) == 400 and len({r["case"] for r in subset}) == 400
    counts = Counter(r["task"] for r in subset)
    assert len(counts) == 10 and set(counts.values()) == {40}
    outcomes = {(r["case"],r["task"],r["index"],r["state_sha256"],r["seed"]): r["success"] == "True" for r in subset}
    if starts is None:
        starts = set(outcomes)
    assert starts == set(outcomes)
    assert packages.setdefault(checkpoint["package"], outcomes) == outcomes
    wins = sum(outcomes.values())
    assert wins == int(checkpoint["success"])
    print(f"T={stage}: {wins}/400")
assert len(packages) == 4
