import json
import os
import sys
import tempfile

import pretty_midi

sys.path.insert(0, os.path.expanduser("~/YinYang2"))
from yinyang.metrics.inference import score_midi
from yinyang.metrics.scoring import ContinuityMetric

from motifsteer.strict import find_runs
from motifsteer.tokens import load_pieces

# scores live runs with keshav's continuity metric next to what the real piece played after the same context.
# consistency = later 512 token crops vs the first one, diversity = how many different sounding crops,
# fit = similarity of the last 10 s of context to each 10 s of what came after
# python scorestuff.py <live jsons...>
LENGTH = 30.0
DATA = os.environ.get("MOTIF_DATA", os.path.expanduser("~/data"))


def to_midi(notes, path):
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(0)
    t0 = notes[0][0]
    for s, e, p, v in notes:
        inst.notes.append(pretty_midi.Note(int(v), int(p), s - t0, max(e, s + 0.01) - t0))
    pm.instruments.append(inst)
    pm.write(path)


def score(metric, ctx, gen):
    # ctx and gen are notes on the same clock, gen starting right after ctx
    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as f:
        path = f.name
    try:
        to_midi(gen, path)
        g = score_midi(path, metric)
        to_midi(ctx + gen, path)
        cut = gen[0][0] - ctx[0][0]
        fit = []
        for a in (0, 10, 20):
            # an empty 10 s (the music stopped) has nothing to score
            if not any(cut + a <= n[0] - ctx[0][0] < cut + a + 10 for n in gen):
                fit.append(None)
                continue
            fit.append(score_midi(path, metric, segments=[max(cut - 10, 0), cut, cut + a, cut + a + 10])["similarity"])
    finally:
        os.remove(path)
    return {"consistency": g["consistency"], "diversity": g["diversity"], "segments": g["segments"], "fit": fit}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


if __name__ == "__main__":
    metric = ContinuityMetric.from_checkpoint(device="cuda")
    root = os.path.join(DATA, "maestro-v3.0.0")
    pieces = {p["key"]: p for p in load_pieces(root, os.path.join(root, "maestro-v3.0.0.csv"), "validation", os.path.join(DATA, "token-cache-validation.pkl"))}
    out = {}

    for fn in sys.argv[1:]:
        runs = json.load(open(fn))
        name = os.path.basename(fn).replace(".json", "")
        res, real = [], []
        for r in runs:
            ctx = [n for n in r["notes"] if n[0] <= r["gen_start"]]
            end = r["gen_start"] + r.get("length", LENGTH)
            gen = [n for n in r["notes"] if r["gen_start"] < n[0] < end]
            res.append(score(metric, ctx, gen))
            # how often the motif that's on comes back, per minute it was on
            on = [(t, k) for t, k in r["cued"]] + [(end, None)]
            got = sum(len([x for x in find_runs(gen, r["a" if k == 0 else "b"], True) if t <= min(gen[i][0] for i in x) < u]) for (t, k), (u, _) in zip(on, on[1:]))
            res[-1]["motif per min"] = got / (end - on[0][0]) * 60
            # same context, what the pianist really played next
            if not out.get("real"):
                piece = [list(n) for n in pieces[r["piece"]]["raw"]]
                after = [n for n in piece if r["gen_start"] < n[0] < end]
                real.append(score(metric, ctx, after))
                # a real pianist bringing back the piece's own motif, b is from another piece so it never would
                real[-1]["motif per min"] = len(find_runs(after, r["a"], True)) / (end - r["gen_start"]) * 60
        out[name] = res
        if real:
            out["real"] = real

    for name, res in out.items():
        # None = no piece had enough music for it
        f = lambda xs: "-" if mean(xs) is None else f"{mean(xs):.3f}"
        print(f"{name}: consistency {f([x['consistency'] for x in res])}, diversity {f([x['diversity'] for x in res])}, segments {f([x['segments'] for x in res])}, "
              f"fit 0-10 s {f([x['fit'][0] for x in res])}, 10-20 s {f([x['fit'][1] for x in res])}, 20-30 s {f([x['fit'][2] for x in res])}, "
              f"motif per min {f([x['motif per min'] for x in res])}")
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "continuity_live.json"), "w") as f:
        json.dump(out, f)
