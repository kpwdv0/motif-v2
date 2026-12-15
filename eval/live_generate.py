import json
import os
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import motifsteer.generate as lt
from motifsteer.generate import pick_other_motif, run
from motifsteer.strict import find_runs
from motifsteer.tokens import MODEL, REV, CFG, load_pieces, relength_motifs, sample_window

# live mode: the normal chunked generation with all the listeningtokens options (steady, fitkey, dry, pitch, retry, kick...),
# but it only runs AHEAD seconds past what's playing, and a press changes the motif from the next chunk on.
# so a press takes up to AHEAD + one chunk to come in, and if a chunk takes too long the playback waits for it
# python livestuff.py <checkpoint or base> <pieces> <guidance> [listeningtokens options] [ahead2]

PRESSES = [(1.0, 0), (11.0, 1), (21.0, 0)]  # playback seconds, which motif (None = stop)
LENGTH = 30.0
AHEAD = 2.0
for a in sys.argv[4:]:
    if a.startswith("ahead"):
        AHEAD = float(a[5:])
    # len120 = 2 min with a press every 30 s (a b a b), long enough for diversity to mean something
    if a.startswith("len") and a[3:].isdigit():
        LENGTH = float(a[3:])
        PRESSES = [(1.0 + 30 * i, i % 2) for i in range(int(LENGTH // 30))]
DATA = os.environ.get("MOTIF_DATA", os.path.expanduser("~/data"))
# plan items are (motif, weight) here
lt.FADE = True


def live(model, tok, cfg, ctx, motifs, presses, seed, length=LENGTH):
    # a and b get a plan step each that's already over, so retry knows them both
    plan = [(-1, [(m, 1)], "x") for m in motifs] + [(length, [], "-")]
    todo = sorted(presses)
    gen0 = ctx[-1][0]
    cued = []
    clock = {"stall": 0.0}
    start = time.time()

    def wait(t, notes):
        while True:
            play = time.time() - start - clock["stall"]
            if t < play:
                # ran out of music, playback sits still until this chunk is done
                clock["stall"] += play - t
                play = t
            while todo and play >= todo[0][0]:
                p, k = todo.pop(0)
                cued.append((gen0 + p, k))
                plan[-1:] = [(t, plan[-1][1], plan[-1][2]), (length, [] if k is None else [(motifs[k], 1)], str(k))]
            if t - play <= AHEAD:
                return
            time.sleep(0.02)

    notes, gen_start, chunks = run(model, tok, cfg, ctx, plan, seed, timed=True, wait=wait)
    return [n for n in notes if n[0] > gen_start], cued, clock["stall"], chunks


def latency(notes, m, cued, k):
    # seconds from each press of motif k to it starting, None if it never does within 8 s
    starts = sorted(min(notes[i][0] for i in r) for r in find_runs(notes, m, True))
    res = []
    for t, j in cued:
        if j == k:
            got = [s - t for s in starts if -0.2 <= s - t < 8]
            res.append(got[0] if got else None)
    return res


if __name__ == "__main__":
    ckpt, n = sys.argv[1], int(sys.argv[2])
    split = "test" if lt.TEST else "validation"

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    if ckpt != "base":
        model.load_state_dict(torch.load(ckpt))
    model = model.to("cuda", torch.bfloat16).eval()
    if lt.ARIA or lt.FAR_BASE:
        lt.BASE = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True).to("cuda").eval()

    root = os.path.join(DATA, "maestro-v3.0.0")
    pieces = load_pieces(root, os.path.join(root, "maestro-v3.0.0.csv"), split, os.path.join(DATA, f"token-cache-{split}.pkl"))
    cfg = {**CFG, "full_context": lt.FULL}
    if lt.LONG:
        cfg.update(motif_len=14, target_seconds=6.0)
    if lt.LONG or lt.EXACT:
        relength_motifs(pieces, cfg["motif_len"], lt.EXACT, min_seconds=lt.TUNES, seconds=lt.SECS)
    rng = random.Random(5)
    res = []

    while len(res) < n:
        piece = rng.choice(pieces)
        w = sample_window(piece, cfg, tok, rng, need_motifs=True)
        if w is None:
            continue
        a = [tuple(x) for x in w["motif_cands"][0]]
        b = pick_other_motif(pieces, piece, a, rng)
        if b is None:
            continue

        # ctx30 only changes how far back it looks while generating, the starting music is still the same 10 s
        gen_cfg = {**cfg, "context_seconds": lt.CTX} if lt.CTX else cfg
        notes, cued, stall, chunks = live(model, tok, gen_cfg, w["context_notes"], [a, b], PRESSES, seed=len(res))
        r = {"piece": piece["key"], "a": a, "b": b, "notes": [list(x) for x in w["context_notes"]] + notes, "gen_start": w["context_notes"][-1][0],
             "cued": cued, "stall": stall, "length": LENGTH, "chunks": chunks, "wait a": latency(notes, a, cued, 0), "wait b": latency(notes, b, cued, 1),
             "a per min": len(find_runs(notes, a, True)) / LENGTH * 60, "b per min": len(find_runs(notes, b, True)) / LENGTH * 60}
        res.append(r)
        print(f"piece {len(res)}: stalled {stall:.1f} s, tries {sum(c['ran'] for c in chunks)}/{len(chunks)}, wait a {r['wait a']}, wait b {r['wait b']}", flush=True)

    os.makedirs("listening-tokens", exist_ok=True)
    out = os.path.join("listening-tokens", "live_" + os.path.basename(ckpt).replace(".pt", "") + "_g" + sys.argv[3] + "".join("_" + x for x in sys.argv[4:]) + ".json")
    with open(out, "w") as f:
        json.dump(res, f)
    print("saved", out)
