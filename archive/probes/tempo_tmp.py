import json, math, os
import numpy as np
from motifsteer.tokens import load_pieces, beat_grid

P30 = "_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n24_ctx30.json"
L = "listening-tokens/live_checkpoint_"
runs = {m: json.load(open(L + m + P30)) for m in ("mixed30", "grpo30", "grpo30s")}
runs["grpo2 10s"] = json.load(open(L + "grpo2_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n48.json"))[:24]
DATA = os.path.expanduser("~/data"); root = os.path.join(DATA, "maestro-v3.0.0")
pieces = {p["key"]: p for p in load_pieces(root, os.path.join(root, "maestro-v3.0.0.csv"), "validation", os.path.join(DATA, "token-cache-validation.pkl"))}

def meter(notes, g):
    # per 12 s stretch: find the beat, score each beat's accent (loud, bass, chord size), then see whether
    # accents repeat every 3 or every 4 beats, how strongly, and whether the same bar holds into the next stretch
    out, prev = [], None
    for a in np.arange(g, g + 108, 6):
        ns = [n for n in notes if a <= n[0] < a + 12]
        if len(ns) < 16:
            prev = None
            continue
        x = np.zeros(1201)
        for s, e, pitch, v in ns:
            x[int((s - a) * 100)] += 1
        x = np.convolve(x, np.hanning(7), "same"); x -= x.mean()
        ac = np.correlate(x, x, "full")[1200:]
        if ac[0] <= 0:
            prev = None
            continue
        beat = int(ac[33:100].argmax()) + 33
        ph = int(np.argmax([x[i::beat].sum() for i in range(beat)]))
        acc = []
        for t in np.arange(a + ph / 100, a + 12, beat / 100):
            near = [n for n in ns if abs(n[0] - t) < 0.06]
            acc.append(sum(n[3] / 127 * (2 if n[2] < 55 else 1) for n in near))
        acc = np.array(acc)
        if len(acc) < 9 or acc.std() == 0:
            prev = None
            continue
        best = (0, None)
        for m in (3, 4):
            for q in range(m):
                c = (acc[q::m].mean() - np.delete(acc, np.s_[q::m]).mean()) / acc.std()
                if c > best[0]:
                    best = (c, (m, q, beat))
        out.append((best[0], prev is not None and best[1] is not None and best[1][0] == prev[0] and abs(math.log(best[1][2] / prev[2])) < 0.08))
        prev = best[1]
    return np.mean([o[0] for o in out]), np.mean([o[1] for o in out[1:]]) if len(out) > 1 else 0

ref = runs["mixed30"]
names = [("real", None)] + [(m, runs[m]) for m in runs]
for name, ws in names:
    res = []
    for i, w in enumerate(ref):
        g = w["gen_start"]
        if name == "real":
            notes = [list(n) for n in pieces[w["piece"]]["raw"] if n[0] < g + 120]
        else:
            notes = [n for n in ws[i]["notes"] if n[0] < g + 120]
        res.append(meter(notes, g))
    print(f"{name:10s} downbeat accent strength {np.mean([r[0] for r in res]):.3f}, same meter holds {100 * np.mean([r[1] for r in res]):.0f}% of the time", flush=True)
