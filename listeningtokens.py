import json
import os
import random
import sys
import tempfile
from collections import Counter

import pretty_midi
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from doingstuff import skyline_melody
from strictstuff import find_runs
from tokenstuff import CFG, load_pieces, relength_motifs, sample_window, generate_guided, generate_mix, notes_to_ids, foreign_motifs, is_pair

# same as listeningstuff but for the motif token model: motifs go in front of the prompt,
# generate a couple seconds at a time, so switching = changing the prefix for the next chunk.
# "blend" here means the chunks around a switch get both motifs in the prefix

# python listeningtokens.py <checkpoint> <windows> <guidance> [neg] [full]
# neg = guidance pushes away from the motif before the switch instead of away from no motif
# full = the model sees all of the piano, not just the melody (for checkpoints trained with full)
CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/motif/checkpoint_ctx10s.pt")
N_WINDOWS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
GUIDANCE = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
NEG = "neg" in sys.argv[4:]
FULL = "full" in sys.argv[4:]
LONG = "long" in sys.argv[4:]  # 14 note motifs, for checkpoints trained with long
EXACT = "exact" in sys.argv[4:]  # motifs that repeat with the same steps and rhythm
PITCH = "pitch" in sys.argv[4:]  # guidance only on notes, not timing
SPACE = "space" in sys.argv[4:]  # push less right after the motif played and more when it hasn't for a while
FADE = "fade" in sys.argv[4:]  # blend fades the strength over from one motif to the other instead of giving both
KEYS = "keys" in sys.argv[4:]  # for models trained with transpose: the motif counts in any key when spacing it out
FITKEY = "fitkey" in sys.argv[4:]  # a motif that comes on gets moved into the key the music is in right now
MIN_P = 0.035 if "minp" in sys.argv[4:] else 0.0  # skip notes way less likely than the best one
SHORT = "short" in sys.argv[4:]  # 6 chunks (about 30 s) of A B A instead of 12, just the cut and the blend
ARIA = "aria" in sys.argv[4:]  # plain aria is the no motif side of guidance, so the music comes from aria and only the motif push from ours
AWAY = "away" in sys.argv[4:]  # with space, push a bit away from the motif right after it played instead of just not pushing
HANDOVER = "handover" in sys.argv[4:]  # blend gives both motifs in one prefix in the order they should come, for models trained with handover
THIRTY = "thirty" in sys.argv[4:]  # like short but goes by seconds, 10 s each of A B A, chunks can be any size
SPACE_LO, SPACE_HI = 5.0, 15.0  # seconds since the motif last played: no push before LO, full push after HI
DATA = os.path.expanduser("~/data")
OUT = "listening-tokens"
CHUNK = 60  # tokens, about 2s which is what it was trained to fill
for a in sys.argv[4:]:
    if a.startswith("chunk"):  # like chunk180, no = since windows bat files split on it
        CHUNK = int(a[5:])
BASE = None  # plain aria, only loaded with aria
CTX = None  # ctx30 = the model looks back 30 s while generating instead of 10, the seed music stays the same
for a in sys.argv[4:]:
    if a.startswith("ctx"):
        CTX = float(a[3:])


def ids_to_notes(tok, ids):
    # own temp file each time so a few runs can go at once
    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as f:
        path = f.name
    tok.decode(ids).to_midi().save(path)

    try:
        pm = pretty_midi.PrettyMIDI(path)
    finally:
        os.remove(path)

    return sorted([n.start, n.end, n.pitch, n.velocity] for inst in pm.instruments for n in inst.notes)


def pick_other_motif(pieces, piece, a, rng):
    # B comes from another piece and barely shares pitch classes with A,
    # so if B's notes show up after the switch it's because of B, not the key
    a_pc = {n[2] % 12 for n in a}

    # long motifs use more pitch classes so let them share a few more
    limit = max(2, len(a_pc) // 2)

    for _ in range(30):
        for m in foreign_motifs(pieces, piece, 3, rng, len(a)):
            if len({n[2] % 12 for n in m} & a_pc) <= limit:
                return [tuple(n) for n in m]
    return None


def only_cov(notes, m, other):
    # share of the motif's pitch classes that aren't in the other motif and got played
    mine = {n[2] % 12 for n in m} - {n[2] % 12 for n in other}
    if not mine:
        return 0.0
    return len(mine & {n[2] % 12 for n in notes}) / len(mine)


def shape(notes, m):
    """best share of the motif's intervals (give or take a semitone) found in a row in the melody, so key doesn't matter"""
    mel = [n[2] for n in skyline_melody([tuple(n[:4]) for n in notes])]
    want = [b[2] - a[2] for a, b in zip(m, m[1:])]
    got = [b - a for a, b in zip(mel, mel[1:])]
    best = 0

    for s in range(len(got) - len(want) + 1):
        hits = sum(abs(got[s + j] - want[j]) <= 1 for j in range(len(want)))
        best = max(best, hits / len(want))
    return best


def since_last(notes, m):
    # seconds since the motif last finished, looking at the last 30 s
    end = notes[-1][0]
    recent = [n for n in notes if n[0] > end - 30]
    runs = find_runs(recent, m, KEYS)
    if not runs:
        return 99.0
    return end - max(recent[i][0] for run in runs for i in run)


def strength(notes, m):
    if is_pair(m):
        return 1.0  # handover chunks are short, just push
    t = since_last(notes, m)
    if t > 2 * SPACE_HI:
        return 4 / 3  # been a long time, push a bit harder
    if AWAY and t < SPACE_LO:
        return -0.3  # just played, steer away so it doesn't play it again right away
    return min(max((t - SPACE_LO) / (SPACE_HI - SPACE_LO), 0.0), 1.0)


def fit_key(notes, m):
    # the 7 pitch classes played most in the last 8 s are about the key, move the motif so most of it lands in them
    end = notes[-1][0]
    weight = Counter()
    for n in notes:
        if n[0] > end - 8:
            weight[n[2] % 12] += min(n[1] - n[0], 1.0)
    scale = {pc for pc, _ in weight.most_common(7)}

    # ties go to the smallest move
    k = max(range(-6, 6), key=lambda k: (sum((p + k) % 12 in scale for s, e, p in m), -abs(k)))
    return [(s, e, p + k) for s, e, p in m], k


def run(model, tok, cfg, seed_notes, plan, seed, timed=False):
    torch.manual_seed(seed)
    notes = [list(n) + [80] if len(n) == 3 else list(n) for n in seed_notes]
    gen_start = notes[-1][0]
    chunks = []
    moved, last = {}, []

    for i in range(1000 if timed else len(plan)):
        if timed:
            # timed plans are (until this many seconds in, motifs, label), stop after the last one
            t = notes[-1][0] - gen_start
            part = next((x for x in plan if t < x[0]), None)
            if part is None:
                break
            motifs, lab = part[1], part[2]
        else:
            motifs = plan[i]

        mel = notes if cfg["full_context"] else skyline_melody(notes)
        end = mel[-1][0]
        ctx = [n for n in mel if n[0] > end - cfg["context_seconds"]]

        # last motifs that were different from these ones
        neg = next((p for p in plan[i - 1::-1] if p != motifs), None) if NEG and i > 0 and not timed else None

        shifts = []
        if FITKEY:
            # pick the key when the motif comes on, then it stays in that key until it goes off
            now = [m for m, w in motifs] if SPACE or FADE else motifs
            singles = [x for m in now for x in (m if is_pair(m) else [m])]
            for m in singles:
                if not any(m is x for x in last):
                    moved[id(m)] = fit_key(notes, m)
            last = singles
            shifts = [moved[id(m)][1] for m in singles]

            # a pair gets each of its motifs moved
            move = lambda m: [moved[id(x)][0] for x in m] if is_pair(m) else moved[id(m)][0]
            if SPACE or FADE:
                motifs = [(move(m), w) for m, w in motifs]
            else:
                motifs = [move(m) for m in motifs]
        if SPACE or FADE:
            # plan items are (motif, fade weight) here
            parts = [(m, GUIDANCE * w * (strength(notes, m) if SPACE else 1)) for m, w in motifs]
            gen = generate_mix(model, tok, mel, parts, cfg, max_new_tokens=CHUNK, min_p=MIN_P, none_model=BASE)
        else:
            gen = generate_guided(model, tok, mel, motifs, cfg, max_new_tokens=CHUNK, guidance=GUIDANCE, neg_list=neg, pitch_only=PITCH)

        # new notes = whatever decodes from context+gen that wasn't already in the context
        ctx_ids = notes_to_ids(ctx, tok)
        before = Counter((round(n[0], 2), n[2]) for n in ids_to_notes(tok, ctx_ids))
        new = []

        for n in ids_to_notes(tok, ctx_ids + [t for t in gen if t != tok.eos_token_id]):
            k = (round(n[0], 2), n[2])
            if before[k]:
                before[k] -= 1
                continue
            new.append([n[0] + ctx[0][0], n[1] + ctx[0][0], n[2], n[3]])

        if not new:
            break

        chunks.append({"start": min(n[0] for n in new), "motifs": len(motifs), "new": len(new), "shifts": shifts})
        if timed:
            chunks[-1]["label"] = lab
        notes += new

    return notes, gen_start, chunks


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)

    tok = AutoTokenizer.from_pretrained("loubb/aria-medium-base", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained("loubb/aria-medium-base", trust_remote_code=True)
    if CKPT != "base":
        model.load_state_dict(torch.load(CKPT))
    model = model.to("cuda").eval()
    if ARIA:
        BASE = AutoModelForCausalLM.from_pretrained("loubb/aria-medium-base", trust_remote_code=True).to("cuda").eval()

    root = os.path.join(DATA, "maestro-v3.0.0")
    pieces = load_pieces(root, os.path.join(root, "maestro-v3.0.0.csv"), "validation", os.path.join(DATA, "token-cache-validation.pkl"))
    cfg = {**CFG, "full_context": FULL}
    if LONG:
        cfg.update(motif_len=14, target_seconds=6.0)
    if LONG or EXACT:
        relength_motifs(pieces, cfg["motif_len"], EXACT)
    rng = random.Random(5)
    tag = f"_g{GUIDANCE:g}{'_neg' if NEG else ''}{'_full' if FULL else ''}{'_long' if LONG else ''}{'_exact' if EXACT else ''}{'_pitch' if PITCH else ''}{'_chunk' + str(CHUNK) if CHUNK != 60 else ''}{'_ctx%g' % CTX if CTX else ''}{'_space' if SPACE else ''}{'_fade' if FADE else ''}{'_keys' if KEYS else ''}{'_fitkey' if FITKEY else ''}{'_minp' if MIN_P else ''}{'_short' if SHORT else ''}{'_thirty' if THIRTY else ''}{'_aria' if ARIA else ''}{'_away' if AWAY else ''}{'_handover' if HANDOVER else ''}"
    out_path = os.path.join(OUT, os.path.basename(CKPT).replace(".pt", "") + tag + ".json")

    res = []
    while len(res) < N_WINDOWS:
        piece = rng.choice(pieces)
        w = sample_window(piece, cfg, tok, rng, need_motifs=True)
        if w is None:
            continue

        a = [tuple(n) for n in w["motif_cands"][0]]
        b = pick_other_motif(pieces, piece, a, rng)
        if b is None:
            continue

        # which motifs go in the prefix for each of the 12 chunks
        which = {"-": [], "A": [a], "B": [b], "AB": [a, b], "BA": [b, a]}
        if SPACE or FADE:
            # same plans but with a weight per motif, fade goes 2/3 1/3 then 1/3 2/3
            which = {"-": [], "A": [(a, 1)], "B": [(b, 1)], "AB": [(a, 1), (b, 1)], "BA": [(b, 1), (a, 1)],
                     "AB1": [(a, 2 / 3), (b, 1 / 3)], "AB2": [(a, 1 / 3), (b, 2 / 3)], "BA1": [(b, 2 / 3), (a, 1 / 3)], "BA2": [(b, 1 / 3), (a, 2 / 3)]}
        if HANDOVER:
            # both motifs in one prefix, first one first, like the handover training examples
            which["AB"] = [([a, b], 1)]
            which["BA"] = [([b, a], 1)]

        labels = {
            "no motif": ["-"] * 12,
            "A A A": ["A"] * 12,
            "A B A cut": ["A"] * 4 + ["B"] * 4 + ["A"] * 4,
            "A B A blend": ["A"] * 3 + ["AB"] * 2 + ["B"] * 2 + ["BA"] * 2 + ["A"] * 3,
        }

        if SHORT:
            labels = {"A B A cut": ["A", "A", "B", "B", "A", "A"], "A B A blend": ["A", "AB", "B", "B", "BA", "A"]}

        item = {"piece": piece["key"], "a": a, "b": list(b), "versions": []}

        if THIRTY:
            # seconds each part ends at
            labels = {"A B A cut": [(10, "A"), (20, "B"), (30, "A")],
                      "A B A blend": [(8, "A"), (12, "AB2" if FADE else "AB"), (18, "B"), (22, "BA2" if FADE else "BA"), (30, "A")]}

        for name, labs in labels.items():
            if FADE and name == "A B A blend" and not THIRTY:
                labs = ["A", "AB2", "B", "B", "BA2", "A"] if SHORT else ["A"] * 3 + ["AB1", "AB2"] + ["B"] * 2 + ["BA1", "BA2"] + ["A"] * 3
            plan = [(t, which[l], l) for t, l in labs] if THIRTY else [which[l] for l in labs]
            gen_cfg = {**cfg, "context_seconds": CTX} if CTX else cfg
            notes, gen_start, chunks = run(model, tok, gen_cfg, w["context_notes"], plan, seed=len(res), timed=THIRTY)
            if THIRTY:
                labs = [c["label"] for c in chunks]
            for c, lab in zip(chunks, labs):
                c["label"] = lab[:2]  # AB1 and AB2 both show as AB

            # how much of A's and B's own pitch classes each chunk plays
            for i, c in enumerate(chunks):
                stop = chunks[i + 1]["start"] if i + 1 < len(chunks) else 1e9
                seg = [n for n in notes if c["start"] <= n[0] < stop]
                c["cov_a"] = only_cov(seg, a, b)
                c["cov_b"] = only_cov(seg, b, a)
                c["shape_a"] = shape(seg, a)
                c["shape_b"] = shape(seg, b)

            item["versions"].append({"name": name, "gen_start": gen_start, "chunks": chunks, "notes": notes})

            mid = chunks[4:8]
            print(f"window {len(res)} {name}: B in middle chunks {sum(c['cov_b'] for c in mid) / max(len(mid), 1):.2f}, A {sum(c['cov_a'] for c in mid) / max(len(mid), 1):.2f}", flush=True)

        res.append(item)

        with open(out_path, "w") as f:
            json.dump(res, f)  # saved every window so a crash doesn't lose everything
