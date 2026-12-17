import json
import os
import random
import sys
import tempfile
from collections import Counter

import pretty_midi
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from motifsteer.motifs import skyline_melody
from motifsteer.strict import find_runs
from motifsteer.tokens import MODEL, REV, CFG, load_pieces, relength_motifs, sample_window, generate_guided, generate_mix, beat_grid, notes_to_ids, foreign_motifs, is_pair
from motifsteer import paths

# same as listeningstuff but for the motif token model: motifs go in front of the prompt,
# generate a couple seconds at a time, so switching = changing the prefix for the next chunk.
# "blend" here means the chunks around a switch get both motifs in the prefix

# python listeningtokens.py <checkpoint> <windows> <guidance> [neg] [full]
# neg = guidance pushes away from the motif before the switch instead of away from no motif
# full = the model sees all of the piano, not just the melody (for checkpoints trained with full)
CKPT = sys.argv[1] if len(sys.argv) > 1 else "checkpoint_ctx10s.pt"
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
RETRY = "retry" in sys.argv[4:]  # redo a chunk if it plays a motif again right after it just played, or plays one that's off
TUNES = 2.0 if "tunes" in sys.argv[4:] else 0  # only motifs that last at least 2 s, so different pieces than without it
SECS = next((float(a[4:]) for a in sys.argv[4:] if a.startswith("secs")), 0)  # secs3 = motifs of any length that last about 3 s, for checkpoints trained with it
MORPH = "morph" in sys.argv[4:]  # blend uses one in between motif (rhythm of the old one, notes of the new one) instead of both at once
KICK = "kick" in sys.argv[4:]  # right after a motif comes on, redo chunks that don't play it yet (so b shows up sooner after a switch)
TEST = "test" in sys.argv[4:]  # pieces from maestro's test split, nothing was tuned on these
FAIR = "fair" in sys.argv[4:]  # every chunk and try gets its own seed, so with and without retry the first try is the same
LEAN = "lean" in sys.argv[4:]  # with fair, skip the versions that come out the same as the plain run (no motif, and the cut for morph only)
BATCH = "batch" in sys.argv[4:]  # retry and kick tries all run at once in one batch, much faster but not the same seeds as fair
CUTAWAY = "cutaway" in sys.argv[4:]  # for 6 s after a switch, push away from the motif that just went off
FAR = 0  # like far40, the music comes from a no motif run that looks back 40 s so it keeps going across chunks, the motif only pushes on top
FAR_BASE = "farbase" in sys.argv[4:]  # with far, plain aria does that long run instead of ours
DRY = 0.0  # like dry1, copy penalty on pitches so it doesn't loop what it just played, only after the motif came out once in this part
STEADY = 0.0  # like steady2, onsets off the beat the music has right now get pushed down so the tempo stays straight
LOCK = "lock" in sys.argv[4:]  # with steady, keep the beat of the real opening the whole time instead of measuring it again each chunk
BASS = 0.0  # bass2 = push the left hand back toward how much of it the real opening had (see generate_mix)
LOUD = 0.0  # loud4 = same for loudness
BOOST = 0.0  # like boost2, for BOOST_SECS after a motif comes on the model looks harder at the motif in the prefix (keshav's idea, no training)
for a in sys.argv[4:]:
    if a.startswith("far") and a[3:].isdigit():
        FAR = float(a[3:])
    if a.startswith("dry"):
        DRY = float(a[3:] or 1)
    if a.startswith("steady"):
        STEADY = float(a[6:] or 1)
    if a.startswith("bass"):
        BASS = float(a[4:] or 2)
    if a.startswith("loud"):
        LOUD = float(a[4:] or 4)
    if a.startswith("boost"):
        BOOST = float(a[5:] or 2)
TEMP = 0.9  # temp0.8 = less random sampling, to see if the drift is just randomness piling up
for a in sys.argv[4:]:
    if a.startswith("temp"):
        TEMP = float(a[4:])
TRIES = 4  # for retry, keeps the try with the fewest repeats
REST = 6.0  # for retry, seconds from one start of a motif to the next before it's too soon
BOOST_SECS = 6.0
SPACE_LO, SPACE_HI = 5.0, 15.0  # seconds since the motif last played: no push before LO, full push after HI
DATA = paths.DATA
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


def morph(x, y):
    # x's timing with y's notes
    return [(s, e, q[2]) for (s, e, p), q in zip(x, y)]


def singles(motifs):
    # the motifs in one plan step, pairs split up
    ms = [m for m, w in motifs] if SPACE or FADE else motifs
    return [x for m in ms for x in (m if is_pair(m) else [m])]


def new_notes(tok, ctx, gen):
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
    return new


def repeats(notes, new, on, off):
    """how many times the new notes start a motif that's on less than REST s after it last started, or start one that's off"""
    t0 = min(n[0] for n in new)
    recent = [n for n in notes if n[0] > t0 - 20] + new
    bad = 0

    for m in on:
        starts = sorted(min(recent[i][0] for i in r) for r in find_runs(recent, m, True))
        # two at once is both hands playing it, not a repeat
        bad += sum(y >= t0 and 0.5 < y - x < REST for x, y in zip(starts, starts[1:]))
    for m in off:
        bad += sum(min(recent[i][0] for i in r) >= t0 for r in find_runs(recent, m, True))
    return int(bad)


def shows_up(notes, new, m):
    # does the motif get played (any key) with at least one of its notes in the new ones
    t0 = min(n[0] for n in new)
    recent = [n for n in notes if n[0] > t0 - 3] + new
    return any(max(recent[i][0] for i in r) >= t0 for r in find_runs(recent, m, True))


def run(model, tok, cfg, seed_notes, plan, seed, timed=False, wait=None):
    # wait gets called with the seconds made so far and the notes before each chunk, live mode uses it to hold back and to change the plan
    torch.manual_seed(seed)
    notes = [list(n) + [80] if len(n) == 3 else list(n) for n in seed_notes]
    g = beat_grid(notes) if LOCK else None
    lock = (g[0], g[1] + notes[0][0]) if g else None
    opening = [n for n in notes if n[0] > notes[-1][0] - 30]
    want = sum(n[2] < 55 for n in opening) / len(opening)
    level = sum(n[3] for n in opening) / len(opening)
    gen_start = notes[-1][0]
    chunks = []
    moved, last = {}, []
    waiting, was_on = set(), []
    gone, came_on = [], {}  # for cutaway (motif, when it went off) and dry (when each one came on)

    # motifs that get a step all to themselves (a and b, not the in between ones), for retry
    steps = [x[1] for x in plan] if timed else plan
    alone = {id(m): m for st in steps for m in singles(st) if len(singles(st)) == 1}

    for i in range(1000 if timed else len(plan)):
        if timed:
            # timed plans are (until this many seconds in, motifs, label), stop after the last one
            t = notes[-1][0] - gen_start
            if wait:
                wait(t, notes)
            part = next((x for x in plan if t < x[0]), None)
            if part is None:
                break
            motifs, lab = part[1], part[2]
        else:
            motifs = plan[i]

        mel = notes if cfg["full_context"] else skyline_melody(notes)
        end = mel[-1][0]
        ctx = [n for n in mel if n[0] > end - cfg["context_seconds"]]
        # aria stops at 8192 tokens, 30 s of note spam went over it once
        ctx = ctx[-600:]

        # last motifs that were different from these ones
        neg = next((p for p in plan[i - 1::-1] if p != motifs), None) if NEG and i > 0 and not timed else None

        now = singles(motifs)

        # for kick, motifs that came on and haven't been played since
        waiting |= {id(m) for m in now if not any(m is x for x in was_on)}
        waiting = {k for k in waiting if any(id(m) == k for m in now)}
        for m in now:
            if not any(m is x for x in was_on):
                came_on[id(m)] = notes[-1][0]
        gone = [(m, t) for m, t in gone if notes[-1][0] - t < 6 and not any(m is x for x in now)]
        gone += [((moved[id(m)][0] if FITKEY else m), notes[-1][0]) for m in was_on if not any(m is x for x in now)]
        was_on = now

        # what counts as off for retry, only when everything on is a or b
        off = [m for k, m in alone.items() if all(id(x) in alone for x in now) and not any(id(x) == k for x in now)]

        shifts = []
        if FITKEY:
            # pick the key when the motif comes on, then it stays in that key until it goes off
            for m in now:
                if not any(m is x for x in last):
                    moved[id(m)] = fit_key(notes, m)
            last = now
            shifts = [moved[id(m)][1] for m in now]

            # a pair gets each of its motifs moved
            move = lambda m: [moved[id(x)][0] for x in m] if is_pair(m) else moved[id(m)][0]
            if SPACE or FADE:
                motifs = [(move(m), w) for m, w in motifs]
            else:
                motifs = [move(m) for m in motifs]
        if SPACE or FADE:
            # plan items are (motif, fade weight) here
            parts = [(m, GUIDANCE * w * (strength(notes, m) if SPACE else 1)) for m, w in motifs]
            if CUTAWAY and now:
                parts += [(m, -0.5) for m, t in gone]

        # dry waits until every motif that's on got played once since it came on
        dry = DRY
        if DRY and now:
            for o, m in zip(now, singles(motifs)):
                if notes[-1][0] - since_last(notes, m) < came_on[id(o)]:
                    dry = 0.0

        boost = BOOST if any(notes[-1][0] - came_on[id(o)] < BOOST_SECS for o in now) else 0.0

        best = None
        k = TRIES if (RETRY or KICK) and now else 1
        if BATCH and (SPACE or FADE):
            gens = generate_mix(model, tok, mel, parts, cfg, max_new_tokens=CHUNK, min_p=MIN_P, none_model=None if FAR else BASE, dry=dry, far=FAR, far_model=BASE if FAR_BASE else None, pitch_only=PITCH, steady=STEADY, n=k, boost=boost, lock=lock, bass=BASS, want=want, loud=LOUD, level=level, temperature=TEMP)
        for tries in range(k):
            if FAIR and not BATCH:
                torch.manual_seed(seed * 100000 + i * 10 + tries)
            if BATCH and (SPACE or FADE):
                gen = gens[tries] if k > 1 else gens
            elif SPACE or FADE:
                gen = generate_mix(model, tok, mel, parts, cfg, max_new_tokens=CHUNK, min_p=MIN_P, none_model=None if FAR else BASE, dry=dry, far=FAR, far_model=BASE if FAR_BASE else None, pitch_only=PITCH, steady=STEADY, boost=boost, lock=lock, bass=BASS, want=want, loud=LOUD, level=level, temperature=TEMP)
            else:
                gen = generate_guided(model, tok, mel, motifs, cfg, max_new_tokens=CHUNK, guidance=GUIDANCE, neg_list=neg, pitch_only=PITCH, temperature=TEMP)
            new = new_notes(tok, ctx, gen)

            bad = repeats(notes, new, singles(motifs), off) if RETRY and now and new else 0
            found = {id(o) for o, m in zip(now, singles(motifs)) if id(o) in waiting and new and shows_up(notes, new, m)} if KICK else set()
            missing = len(waiting) - len(found) if KICK else 0

            # fewest repeats first, then the one that plays the new motif
            if best is None or (bad, missing) < best[0]:
                best = ((bad, missing), new, tries, found)
            if bad == 0 and missing == 0:
                break
        ran = tries + 1
        (bad, missing), new, tries, found = best
        waiting -= found

        if not new:
            break

        chunks.append({"start": min(n[0] for n in new), "motifs": len(motifs), "new": len(new), "shifts": shifts, "tries": tries + 1, "ran": ran, "repeats": bad, "missing": missing, "gone": len(gone) if CUTAWAY else 0, "dry": dry, "boost": boost})
        if timed:
            chunks[-1]["label"] = lab
        notes += new

    return notes, gen_start, chunks


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    if CKPT != "base":
        model.load_state_dict(torch.load(paths.ckpt(CKPT)))
    model = model.to("cuda").eval()
    if ARIA or FAR_BASE:
        BASE = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True).to("cuda").eval()

    root = os.path.join(DATA, "maestro-v3.0.0")
    split = "test" if TEST else "validation"
    pieces = load_pieces(root, os.path.join(root, "maestro-v3.0.0.csv"), split, os.path.join(DATA, f"token-cache-{split}.pkl"))
    cfg = {**CFG, "full_context": FULL}
    if LONG:
        cfg.update(motif_len=14, target_seconds=6.0)
    if LONG or EXACT:
        relength_motifs(pieces, cfg["motif_len"], EXACT, min_seconds=TUNES, seconds=SECS)
    rng = random.Random(5)
    tag = f"_g{GUIDANCE:g}{'_neg' if NEG else ''}{'_full' if FULL else ''}{'_long' if LONG else ''}{'_exact' if EXACT else ''}{'_pitch' if PITCH else ''}{'_chunk' + str(CHUNK) if CHUNK != 60 else ''}{'_ctx%g' % CTX if CTX else ''}{'_space' if SPACE else ''}{'_fade' if FADE else ''}{'_keys' if KEYS else ''}{'_fitkey' if FITKEY else ''}{'_minp' if MIN_P else ''}{'_short' if SHORT else ''}{'_thirty' if THIRTY else ''}{'_aria' if ARIA else ''}{'_away' if AWAY else ''}{'_handover' if HANDOVER else ''}{'_retry' if RETRY else ''}{'_morph' if MORPH else ''}{'_kick' if KICK else ''}{'_tunes' if TUNES else ''}{'_fair' if FAIR else ''}{'_test' if TEST else ''}{'_lean' if LEAN else ''}{'_cutaway' if CUTAWAY else ''}{'_dry%g' % DRY if DRY else ''}{'_far%g' % FAR if FAR else ''}{'_farbase' if FAR_BASE else ''}{'_steady%g' % STEADY if STEADY else ''}{'_lock' if LOCK else ''}{'_bass%g' % BASS if BASS else ''}{'_loud%g' % LOUD if LOUD else ''}{'_batch' if BATCH else ''}{'_secs%g' % SECS if SECS else ''}{'_boost%g' % BOOST if BOOST else ''}"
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
        if MORPH:
            # one in between motif for each switch, a's rhythm with b's notes on the way to b and the other way back
            go = [(morph(a, b), 1)] if SPACE or FADE else [morph(a, b)]
            back = [(morph(b, a), 1)] if SPACE or FADE else [morph(b, a)]
            which.update({"AB": go, "AB1": go, "AB2": go, "BA": back, "BA1": back, "BA2": back})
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

        if LEAN:
            labels.pop("no motif", None)
            if MORPH and not RETRY and not KICK:
                labels.pop("A B A cut", None)  # a a a stays in to check the gpu gives the same notes as the plain run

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
