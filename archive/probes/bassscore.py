import glob, json, os
import numpy as np
from motifsteer.strict import find_runs

# left hand, motif and density for the bass tests next to the versions from last night
fs = sorted(glob.glob("listening-tokens/live_checkpoint_grpo30*_n8_ctx30_steady4*.json"))
for f in fs:
    ws = json.load(open(f))
    gap, share, real, per_min = [], [], [], []
    for r in ws:
        g = r["gen_start"]; end = g + 120
        gen = [n for n in r["notes"] if g < n[0] < end]
        opening = [n for n in r["notes"] if g - 30 < n[0] <= g]
        real.append(sum(n[2] < 55 for n in opening) / len(opening))
        share.append(sum(n[2] < 55 for n in gen) / max(len(gen), 1))
        gap.append(np.mean([not any(t <= n[0] < t + 5 and n[2] < 55 for n in gen) for t in np.arange(g, end, 5)]))
        on = [(t, k) for t, k in r["cued"]] + [(end, None)]
        got = sum(1 for (t, k), (u, _) in zip(on, on[1:]) for x in find_runs(gen, r["a" if k == 0 else "b"], True, keep=0.5) if t <= min(gen[i][0] for i in x) < u)
        per_min.append(got / (end - on[0][0]) * 60)
    print(f"{os.path.basename(f)[16:-5]}\n   bass share {100 * np.mean(share):.0f}% (opening {100 * np.mean(real):.0f}%), 5 s stretches with no bass {100 * np.mean(gap):.0f}%, motif plays/min {np.mean(per_min):.1f}, freeze {sum(r['stall'] for r in ws):.0f} s", flush=True)
