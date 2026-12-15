import glob
import json
import os
import numpy as np
from motifsteer.strict import find_runs

# how often and how complete the motif is in every 8-piece test from tonight
for f in sorted(glob.glob("listening-tokens/live_checkpoint_grpo30*_n8_ctx30*.json")) + ["listening-tokens/live_checkpoint_grpo30s_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n24_ctx30.json"]:
    ws = json.load(open(f))[:8]
    cover, per_min, hb = [], [], 0
    for r in ws:
        end = r["gen_start"] + r.get("length", 120)
        gen = [n for n in r["notes"] if r["gen_start"] < n[0] < end]
        on = [(t, k) for t, k in r["cued"]] + [(end, None)]
        got = 0
        for (t, k), (u, _) in zip(on, on[1:]):
            mot = r["a" if k == 0 else "b"]
            for x in find_runs(gen, mot, True, keep=0.5):
                if t <= min(gen[i][0] for i in x) < u:
                    got += 1
                    cover.append(len(x) / len(mot))
        per_min.append(got / (end - on[0][0]) * 60)
        hb += r["wait b"][0] is not None
    dens = np.mean([sum(n[0] > r["gen_start"] for n in r["notes"]) / 120 for r in ws])
    print(f"{os.path.basename(f)[15:-5]}\n   motif plays/min {np.mean(per_min):.1f}, motif notes there {100 * np.mean(cover):.0f}%, B in 8 s {hb}/8, notes/s {dens:.2f}, freeze {sum(r['stall'] for r in ws):.0f} s", flush=True)
