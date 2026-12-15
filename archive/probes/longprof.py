import time
from collections import defaultdict

import training.make_tries as d

spent = defaultdict(float)
calls = defaultdict(int)
def timed(name, fn):
    def go(*a, **k):
        s = time.time()
        r = fn(*a, **k)
        spent[name] += time.time() - s
        calls[name] += 1
        return r
    return go
for name in ("sample", "notes_to_ids", "new_notes", "long_reward", "segs"):
    setattr(d, name, timed(name, getattr(d, name)))
s = time.time()
d.make_long_tries(1, "checkpoint_mixedlen.pt")
print(f"window total {time.time() - s:.1f}s (incl loading)")
for k in spent:
    print(f"{k}: {spent[k]:.1f}s over {calls[k]} calls")
