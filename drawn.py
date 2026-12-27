import json
import os
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import listeningtokens as lt
from listeningtokens import run
from strictstuff import find_runs
from tokenstuff import MODEL, REV, CFG, load_pieces, relength_motifs, sample_window, foreign_motifs

# like livestuff but the motifs look like ones drawn on the study page (16th notes on the c3-c5 grid at some slider speed)
# and the plan starts empty with a fresh motif per press, same as server.py
# python drawn.py <checkpoint or base> <pieces> <guidance> [listeningtokens options]

LENGTH = 120.0
PRESSES = [] if os.environ.get("NOPRESS") else [(1.0 + 30 * i, i % 2) for i in range(4)]
AHEAD = 2.0
# the test split only gets run once, with everything frozen
SPLIT = os.environ.get("MOTIF_SPLIT", "validation")
DATA = os.environ.get("MOTIF_DATA", os.path.expanduser("~/data"))
lt.FADE = True


def drawn(m, rng):
    # snap to 16ths at a slider speed, move octaves into the grid, cut to 2 bars
    bpm = rng.randrange(96, 164, 4)
    q = 60 / bpm / 4
    t0 = m[0][0]
    res = []
    for a, b, p in m:
        c = round((a - t0) / q)
        if res and c <= res[-1][0]:
            continue
        while p < 48:
            p += 12
        while p > 72:
            p -= 12
        res.append((c, max(round((b - t0) / q), c + 1), p))
    res = [(a, min(b, 32), p) for a, b, p in res if a < 32]
    return [(a * q, b * q, p) for a, b, p in res], 60 / bpm


def live(model, tok, cfg, ctx, motifs, seed):
    plan = [(LENGTH, [], "-")]
    todo = list(PRESSES)
    gen0 = ctx[-1][0]
    cued = []
    clock = {"stall": 0.0}
    start = time.time()

    def wait(t, notes):
        while True:
            play = time.time() - start - clock["stall"]
            if t < play:
                clock["stall"] += play - t
                play = t
            while todo and play >= todo[0][0]:
                p, k = todo.pop(0)
                m, beat = motifs[k]
                m = lt.fit_tempo(notes, m, beat) if lt.FITTEMPO else list(m)
                cued.append((gen0 + p, k, m))
                plan[-1:] = [(t, plan[-1][1], plan[-1][2]), (LENGTH, [(m, 1)], str(k))]
            if t - play <= AHEAD:
                return t - play
            time.sleep(0.02)

    notes, gen_start, chunks = run(model, tok, cfg, ctx, plan, seed, timed=True, wait=wait)
    return [n for n in notes if n[0] > gen_start], cued, clock["stall"], [x for c in chunks for x in c.get("placed", [])], chunks


def fit(notes, mel):
    # of the other notes sounding when each melody note starts, how many make a consonant interval with it
    keys = {(round(x[0], 3), x[2]) for x in mel}
    good = tot = 0
    for f in mel:
        for n in notes:
            if (round(n[0], 3), n[2]) not in keys and n[0] <= f[0] + 0.05 and n[1] > f[0]:
                tot += 1
                good += (f[2] - n[2]) % 12 in (0, 3, 4, 5, 7, 8, 9)
    return good, tot


if __name__ == "__main__":
    ckpt, n = sys.argv[1], int(sys.argv[2])
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    if ckpt != "base":
        model.load_state_dict(torch.load(ckpt))
    model = model.to("cuda", torch.bfloat16).eval()

    root = os.path.join(DATA, "maestro-v3.0.0")
    pieces = load_pieces(root, os.path.join(root, "maestro-v3.0.0.csv"), SPLIT, os.path.join(DATA, f"token-cache-{SPLIT}.pkl"))
    cfg = {**CFG, "full_context": lt.FULL}
    if lt.LONG:
        cfg.update(motif_len=14, target_seconds=6.0)
    if lt.LONG or lt.EXACT:
        relength_motifs(pieces, cfg["motif_len"], lt.EXACT, min_seconds=lt.TUNES, seconds=lt.SECS)
    gen_cfg = {**cfg, "context_seconds": lt.CTX} if lt.CTX else cfg
    rng = random.Random(5)
    res = []
    tot = {"gaps": [], "picked": [], "skipped": [], "forced": 0, "partial": 0, "complete": 0, "first": [], "stall": 0.0, "notes": 0, "own": 0, "fit": [0, 0], "real": [0, 0]}

    while len(res) < n:
        piece = rng.choice(pieces)
        w = sample_window(piece, cfg, tok, rng)
        if w is None:
            continue
        ms = [drawn(m, rng) for m in foreign_motifs(pieces, piece, 2, rng)]
        if len(ms) < 2 or any(len(m) < 3 for m, _ in ms):
            continue
        notes, cued, stall, placed, chunks = live(model, tok, gen_cfg, w["context_notes"], ms, seed=len(res))
        g, t = fit(notes, placed)
        tot["fit"][0] += g
        tot["fit"][1] += t
        # real music's melody = the top note of each onset
        real = [list(n) + [80] if len(n) == 3 else list(n) for n in w["context_notes"]]
        tops = {}
        for x in real:
            if x[2] > tops.get(round(x[0], 2), (0, 0, 0))[2]:
                tops[round(x[0], 2)] = x
        g, t = fit(real, list(tops.values()))
        tot["real"][0] += g
        tot["real"][1] += t
        keys = {(round(x[0], 3), x[2]) for x in placed}

        # each press counts the stretched motif it actually sent, until the next press
        part = comp = 0
        for i, (t, k, m) in enumerate(cued):
            end = cued[i + 1][0] if i + 1 < len(cued) else t + 30
            span = [x for x in notes if t - 0.2 <= x[0] < end]
            runs = find_runs(span, m, True)
            p = sorted(min(span[j][0] for j in r) for r in runs)
            tot["own"] += sum(sum((round(span[j][0], 3), span[j][2]) in keys for j in r) < len(r) / 2 for r in runs)
            part += len(p)
            comp += len(find_runs(span, m, True, keep=0.99))
            tot["first"].append(p[0] - t if p else None)
        # with cue: start to start of what got put in, and the best score of the chunks where it could go in
        starts = []
        for x in sorted(placed):
            if not starts or x[0] - last > 1.0:
                starts.append(x[0])
            last = x[0]
        tot["gaps"] += [b - a for a, b in zip(starts, starts[1:]) if b - a < 25]
        for c in chunks:
            if c.get("cue"):
                b = max(max(r) for r in c["cue"])
                if c["bar"] < -1e8:
                    tot["forced"] += 1
                else:
                    tot[("picked" if b >= c["bar"] else "skipped")].append(b)
        tot["partial"] += part
        tot["complete"] += comp
        tot["stall"] += stall
        tot["notes"] += len(notes)
        res.append({"piece": piece["key"], "motifs": ms, "cued": cued, "notes": [list(x) for x in w["context_notes"]] + notes, "gen_start": w["context_notes"][-1][0], "stall": stall})
        print(f"piece {len(res)}: stalled {stall:.1f} s, motif statements {part} ({comp} complete), {len(notes) / LENGTH:.1f} notes/s", flush=True)

    first = [x for x in tot["first"] if x is not None]
    print(f"fits the melody: {tot['fit'][0] / max(tot['fit'][1], 1):.2f} of {tot['fit'][1]} notes under it consonant (real music {tot['real'][0] / max(tot['real'][1], 1):.2f}),"
          f" model's own motif statements {tot['own']}", flush=True)
    print(f"total over {n} pieces: {tot['partial']} statements, {tot['complete']} complete, came in after {len(first)}/{len(tot['first'])} presses"
          f" (avg {sum(first) / max(len(first), 1):.1f} s), stalled {tot['stall']:.0f} s, {tot['notes'] / n / LENGTH:.1f} notes/s", flush=True)
    if lt.CUE:
        g = tot["gaps"]
        mean = sum(g) / max(len(g), 1)
        sd = (sum((x - mean) ** 2 for x in g) / max(len(g), 1)) ** 0.5
        avg = lambda xs: sum(xs) / max(len(xs), 1)
        print(f"cue: {len(g)} gaps between returns, avg {mean:.1f} s, spread {sd:.1f} s, picked {len(tot['picked'])} times (score {avg(tot['picked']):.2f}),"
              f" skipped {len(tot['skipped'])} (score {avg(tot['skipped']):.2f}), forced {tot['forced']}", flush=True)
    os.makedirs("listening-tokens", exist_ok=True)
    out = os.path.join("listening-tokens", "drawn_" + ("" if SPLIT == "validation" else SPLIT + "_") + os.path.basename(ckpt).replace(".pt", "") + "".join("_" + x for x in sys.argv[3:]) + ".json")
    with open(out, "w") as f:
        json.dump(res, f)
    print("saved", out)
