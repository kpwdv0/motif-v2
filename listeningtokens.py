import json
import math
import os
import random
import sys
import tempfile
from collections import Counter

import pretty_midi
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from doingstuff import skyline_melody
from strictstuff import find_runs
from tokenstuff import MODEL, REV, CFG, load_pieces, relength_motifs, sample_window, generate_guided, generate_mix, beat_grid, notes_to_ids, foreign_motifs, is_pair, with_motifs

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
FITTEMPO = "fittempo" in sys.argv[4:]  # stretch a drawn motif so its beat is the music's beat, and steady allows 16ths while one is on
SYNC = "sync" in sys.argv[4:]  # while the motif plays the model only plays chords with it or on the beat, see generate_mix
OVER = "over" in sys.argv[4:]  # with top, up by octaves until its lowest note is at the top line, so it sits over the music not in it
TOP = "top" in sys.argv[4:]  # with fitkey, move the motif by octaves to where the music's top line is, the grid is c3-c5 which is mostly accompaniment
LEAD = "lead" in sys.argv[4:]  # motif notes get played louder and the notes under them softer, so it comes out as the melody
AHEAD = "ahead" in sys.argv[4:]
LAND = next((int(a[4:] or 16) for a in sys.argv[4:] if a.startswith("land")), 0)  # until a cued motif comes in complete, on top and with the music still going, 8 tries a chunk, this many once it is LATE s late
KEEP = next((float(a[4:] or 0.5) for a in sys.argv[4:] if a.startswith("keep")), 0.0)  # keep0.5 = a try only lands if the rest of the music keeps half its pace
CHORD = "chord" in sys.argv[4:]  # finish waits for the chord under the motif note (see generate_mix)
PROG = "prog" in sys.argv[4:]  # with land, a try that's started the pressed motif beats one that hasn't, since an entry takes longer than one chunk
LATE = next((float(a[4:]) for a in sys.argv[4:] if a.startswith("late")), 3.0)  # seconds after a press before land goes up from 8 tries
DUE = "due" in sys.argv[4:]  # finish only helps the motif that was just pressed, not later returns
EASE = next((float(a[4:] or 1.5) for a in sys.argv[4:] if a.startswith("ease")), 0.0)  # while the model is partway through a motif, the push drops to this (see generate_mix)
SAMEY = "samey" in sys.argv[4:]  # tries where the top line keeps going round the same short figure lose, loop only watches the motifs
LOOP = "loop" in sys.argv[4:]  # a motif played complete 3 times in the last 10 s gets no push, and tries that play it again lose, so a short one can't get stuck repeating
HUSH = next((float(a[4:] or 8) for a in sys.argv[4:] if a.startswith("rest")), 0.0)  # after a motif gets played complete, its push is 1 for this many seconds so it doesn't come right back
FINISH = next((float(a[6:] or 2) for a in sys.argv[4:] if a.startswith("finish")), 0.0)  # once the model starts a motif, its next note gets this much more (see generate_mix)
RGAP = "rgap" in sys.argv[4:]  # with ahead, cue again after a random 4 to 20 s, skipped if the model played it by itself since
NUDGE = next((float(a[5:]) for a in sys.argv[4:] if a.startswith("nudge")), 0.0)  # with ahead, a pressed motif that hasn't come in gets a fresh cue every this many seconds, up to 16 s after the press
RECUE = next((float(a[5:]) for a in sys.argv[4:] if a.startswith("recue")), 0.0)  # with ahead, a new cue every this many seconds while the motif is on, so it keeps coming back
CUEG = next((float(a[4:]) for a in sys.argv[4:] if a.startswith("cueg")), 0.0)  # with ahead, extra push toward what the cue changes (with cue - same motif without), for 6 s after a press  # a press puts a cue where the music is up to and the model brings the motif in itself about 2 s later
PLACE = "place" in sys.argv[4:]  # the motif goes in as the melody on the next beat and the model plays around it, again every AGAIN s
AGAIN = 1e9 if "once" in sys.argv[4:] else 8.0  # once = only when it's pressed, to see if the model brings it back by itself
CUE = "cue" in sys.argv[4:]  # with place, no clock: it goes in after the try where the model expects it most (see cue_scores), at least every CUE_HI s
CUE_BAR = 0.0  # how much likelier per token than the scrambled copy before it goes in early
CUE_TOP = 0.7  # it has to beat this share of the last 40 chunks' best scores, the prefix makes it likely almost everywhere
CUE_LO, CUE_HI = 4.0, 16.0  # seconds from one start to the next it can come back in
CUE_FIRST = 4.0  # after a press it's in by then, counting from the end of what's made, which is about 2 s ahead of what's playing
LEVEL = "level" in sys.argv[4:]  # when ours gets quieter than the real opening, what gets played is turned back up (up to 2x), the model never sees it
EVEN = "even" in sys.argv[4:]  # with place, chunks with nothing forced get 4 tries and keep the one closest to how busy the real opening was, aria alone slowly gets busier and busier
LOCK = "lock" in sys.argv[4:]  # with steady, keep the beat of the real opening the whole time instead of measuring it again each chunk
BASS = 0.0  # bass2 = push the left hand back toward how much of it the real opening had (see generate_mix)
UNDER = 0.0  # like under2, with place the model's notes under a motif note stay off the harshest clashes with it (see generate_mix)
BELOW = 0.0  # like below3, with place the model stays under the motif while it plays (see generate_mix)
CALM = 0.0  # like calm2, pushes the next note later while it's way busier than the real opening (see generate_mix)
BOOST = 0.0  # like boost2, for BOOST_SECS after a motif comes on the model looks harder at the motif in the prefix (keshav's idea, no training)
for a in sys.argv[4:]:
    if a.startswith("far") and a[3:].isdigit():
        FAR = float(a[3:])
    if a.startswith("dry"):
        DRY = float(a[3:] or 1)
    if a.startswith("calm"):
        CALM = float(a[4:] or 2)
    if a.startswith("under"):
        UNDER = float(a[5:] or 2)
    if a.startswith("below"):
        BELOW = float(a[5:] or 3)
    if a.startswith("steady"):
        STEADY = float(a[6:] or 1)
    if a.startswith("bass"):
        BASS = float(a[4:] or 2)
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
DATA = os.environ.get("MOTIF_DATA", os.path.expanduser("~/data"))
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


def scale_of(notes):
    # the 7 pitch classes played most in the last 8 s are about the key
    end = notes[-1][0]
    weight = Counter()
    for n in notes:
        if n[0] > end - 8:
            weight[n[2] % 12] += min(n[1] - n[0], 1.0)
    return {pc for pc, _ in weight.most_common(7)}


@torch.no_grad()
def cue_scores(model, tok, cfg, m, seqs, forms):
    """for each try (seqs = the music with that try on the end), each form put on the next beat after it:
    mean log prob per token of the form minus the same for the first form with its pitches scrambled.
    the scrambled copy has the same rhythm and notes, so busy music or a long motif doesn't score higher just for that"""
    device = next(model.parameters()).device
    pre = with_motifs({"context": None, "target": None}, [m], tok)["prefix"].tolist()
    res, at = [], []
    for seq in seqs:
        t0 = next_beat(seq, seq[-1][0] + 0.25)
        vs = sorted(n[3] for n in seq if n[0] > seq[-1][0] - 8)
        v = vs[len(vs) // 2]
        ps = [p for s, e, p in forms[0]]
        random.Random(int(t0 * 1000)).shuffle(ps)
        ctx = [n for n in seq if n[0] > seq[-1][0] - cfg["context_seconds"]][-600:]
        base = notes_to_ids(ctx, tok)
        xs, spans = [], []
        for f in forms + [[(s, e, p) for (s, e, _), p in zip(forms[0], ps)]]:
            ids = notes_to_ids(ctx + [[t0 + s - f[0][0], t0 + e - f[0][0], p, v] for s, e, p in f], tok)
            # the form's tokens start where the ids stop matching the music alone
            a = next((i for i, (x, y) in enumerate(zip(base, ids)) if x != y), len(base))
            xs.append(pre + ids)
            spans.append((len(pre) + a, len(pre) + len(ids)))
        w = max(len(x) for x in xs)
        # padding on the end can't change anything before it in a causal model
        x = torch.tensor([x + [0] * (w - len(x)) for x in xs], device=device)
        lp = F.log_softmax(model(x, return_dict=True).logits.float(), dim=-1)
        got = [lp[i, a - 1:b - 1].gather(-1, x[i, a:b, None]).mean().item() for i, (a, b) in enumerate(spans)]
        res.append([g - got[-1] for g in got[:-1]])
        at.append(t0)
    return res, at


def keys(notes, m, n=1):
    # the n moves that put the most of the motif in the key, ties go to the smallest move
    scale = scale_of(notes)
    return sorted(range(-6, 6), key=lambda k: (-sum((p + k) % 12 in scale for s, e, p in m), abs(k)))[:n]


def fit_key(notes, m, k=None):
    # move the motif so most of it lands in the key
    end = notes[-1][0]
    if k is None:
        k = keys(notes, m)[0]
    if TOP:
        # highest note of each onset in the last 8 s is the top line, the motif's middle goes to the octave nearest its middle
        tops = {}
        for n in notes:
            if n[0] > end - 8:
                tops[round(n[0], 1)] = max(tops.get(round(n[0], 1), 0), n[2])
        if tops:
            top = sorted(tops.values())[len(tops) // 2]
            k += 12 * round((top - sum(p for s, e, p in m) / len(m) - k) / 12)
            # bass-only onsets pull the middle down, so for over it's the top fifth of onsets
            hi = sorted(tops.values())[int(len(tops) * 0.8)]
            while OVER and min(p for s, e, p in m) + k < hi - 2 and max(p for s, e, p in m) + k + 12 <= 103:
                k += 12
        while max(p for s, e, p in m) + k > 108:
            k -= 12
        while min(p for s, e, p in m) + k < 21:
            k += 12
    return [(s, e, p + k) for s, e, p in m], k


def fit_tempo(notes, m, beat):
    # beat = seconds per beat it was drawn at. beat_grid's step is half of the beat it hears,
    # and that can be the real beat or twice or half of it, so stretch by whichever is closest to 1
    g = beat_grid(notes)
    if g is None:
        return m
    s = 2 * g[0] / beat
    while s > 1.42:
        s /= 2
    while s < 0.71:
        s *= 2
    return [(a * s, b * s, p) for a, b, p in m]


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


def next_beat(notes, after):
    # first beat of the last 8 s's grid after this time, or just this time if there's no clear beat
    rec = [n for n in notes if n[0] > notes[-1][0] - 8]
    g = beat_grid(rec)
    if g is None:
        return after
    b = 2 * g[0]
    return rec[0][0] + g[1] + math.ceil((after - rec[0][0] - g[1]) / b) * b


def lead(notes, new, ms, keep=()):
    # only needs the first 3 notes of a run, the rest of it is often still in the next chunk
    recent = [n for n in notes if n[0] > new[0][0] - 6] + new
    mine = set()
    for m in ms:
        for r in find_runs(recent, m, True, octaves=True, keep=min(0.6, 3 / len(m))):
            mine |= {id(recent[i]) for i in r}
    spans = [(n[0], n[1]) for n in recent if id(n) in mine]
    # only what gets played changes (a 5th number), louder notes fed back to the model made it play louder and denser every time
    for n in new:
        if any(n is x for x in keep):
            continue
        if id(n) in mine:
            n.append(min(n[3] + 25, 127))
        elif any(a - 0.05 <= n[0] < b for a, b in spans):
            n.append(max(int(n[3] * 0.7), 15))


def going_round(notes, new, reps=5):
    """does the top line end on the same 3 to 6 note figure played reps times in a row, reaching into the new notes"""
    top = {}
    for n in [n for n in notes if n[0] > notes[-1][0] - 10] + new:
        k = round(n[0], 2)
        top[k] = max(top.get(k, 0), n[2])
    ps = [top[k] for k in sorted(top)]
    for p in range(3, 7):
        r = 0
        while r + p < len(ps) and ps[-1 - r] == ps[-1 - r - p]:
            r += 1
        if (r + p) // p >= reps:
            return True
    return False


def started(notes, new, m, since):
    """how many notes into the motif (any key, from its first note) the music is, with the last one in the new notes, 3 or fewer match by chance too often to count"""
    t0 = min(n[0] for n in new)
    recent = [n for n in notes if n[0] >= since - 0.2] + new
    for j in range(len(m) - 1, 3, -1):
        if any(max(recent[i][0] for i in r) >= t0 for r in find_runs(recent, m[:j], True, keep=0.99)):
            return j
    return 0


def lands(notes, new, m, since):
    """how well the rest of the music keeps going (notes/s while it plays over the 3 s before) if the motif comes in complete (any key)
    with a note in the new ones and at most one note higher while its notes ring, None if it doesn't or the rest drops under KEEP"""
    t0 = min(n[0] for n in new)
    recent = [n for n in notes if n[0] >= since - 3.5] + new
    best = None
    for r in find_runs(recent, m, True, keep=0.99):
        if max(recent[i][0] for i in r) < t0:
            continue
        mine = [recent[i] for i in r]
        rest = [x for x in recent if not any(x is y for y in mine)]
        if sum(any(a[0] <= x[0] < a[1] and x[2] > a[2] for x in rest) for a in mine) > 1:
            continue
        a, b = min(x[0] for x in mine), max(x[0] for x in mine)
        before = sum(a - 3 <= x[0] < a for x in recent) / 3
        keep = sum(a <= x[0] <= b for x in rest) / max(b - a, 0.5) / before if before else 1.0
        if keep >= KEEP and (best is None or abs(math.log(max(keep, 0.01))) < abs(math.log(max(best, 0.01)))):
            best = keep
    return best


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
    # never aims over 10 notes/s, past about 13 the gpu can't keep up and the music freezes
    busy = min(max(len([n for n in notes if n[0] > notes[-1][0] - 10]) / 10, 1.0), 10.0)
    v0 = sorted(n[3] for n in opening)[len(opening) // 2]
    gen_start = notes[-1][0]
    chunks = []
    moved, last = {}, []
    waiting, was_on = set(), []
    gone, came_on = [], {}  # for cutaway (motif, when it went off) and dry (when each one came on)

    # motifs that get a step all to themselves (a and b, not the in between ones), for retry
    steps = [x[1] for x in plan] if timed else plan
    alone = {id(m): m for st in steps for m in singles(st) if len(singles(st)) == 1}
    ahead = None
    queue, owner, said, sung = [], None, {}, []  # for place: motif notes still to go in, whose they are, when each motif last started
    cue_at, checked, next_at, landed, done_at = {}, {}, {}, set(), {}
    gaps = random.Random(5)
    seen = []  # for cue, best score of each chunk that got scored, all motifs together since each press is a new one

    for i in range(100000 if timed else len(plan)):
        if timed:
            # timed plans are (until this many seconds in, motifs, label), stop after the last one
            t = notes[-1][0] - gen_start
            if wait:
                ahead = wait(t, notes)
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
                cue_at[id(m)] = checked[id(m)] = notes[-1][0]
                landed.discard(id(m))
                next_at[id(m)] = notes[-1][0] + gaps.uniform(4, 20)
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

        def put(m, t0, seq):
            # the model gets a normal velocity, the louder one is only for playing it. never under the real opening's, ours fades
            vs = sorted(n[3] for n in seq if n[0] > seq[-1][0] - 8)
            v, loud = max(vs[len(vs) // 2], v0), min(max(vs[int(len(vs) * 0.9)], v0) + 15, 120)
            return [[t0 + s - m[0][0], t0 + e - m[0][0], p, v, loud] for s, e, p in m]

        force, bar = None, None
        if PLACE:
            if not now or owner != id(now[0]):
                queue = []
            if now and not queue and CUE:
                # first time after a press counts from when it came on, after that from its last start
                first = id(now[0]) not in said
                since = notes[-1][0] - (came_on[id(now[0])] if first else said[id(now[0])])
                lo, hi = (0.0, CUE_FIRST) if first else (CUE_LO, CUE_HI)
                # the bar comes down over the last 4 s, and the chunk before hi it goes in no matter what
                xs = sorted(seen[-40:])
                top = max(CUE_BAR, xs[int(len(xs) * CUE_TOP)]) if len(xs) >= 4 and not first else CUE_BAR
                if since >= lo:
                    bar = -1e9 if since >= hi - 2 else top - max(since - (hi - 6), 0) * 0.25
            elif now and not queue and notes[-1][0] - said.get(id(now[0]), -1e9) >= AGAIN:
                t0 = next_beat(notes, notes[-1][0] + 0.25)
                queue = put(singles(motifs)[0], t0, notes)
                owner, said[id(now[0])] = id(now[0]), t0
            if queue:
                force = queue
            # the model knows the motif from the prefix but isn't pushed toward it, that's what made it sound random
            parts = [(m, 1.0) for m, g in parts if g > 0]

        cues = None
        if AHEAD and (SPACE or FADE):
            for o in now:
                if RECUE and notes[-1][0] - cue_at[id(o)] >= RECUE:
                    cue_at[id(o)] = notes[-1][0]
                if NUDGE and id(o) not in landed and notes[-1][0] - came_on[id(o)] < 16 and notes[-1][0] - cue_at[id(o)] >= NUDGE:
                    cue_at[id(o)] = notes[-1][0]
                if RGAP and not is_pair(o) and notes[-1][0] >= next_at[id(o)]:
                    since = [n for n in notes if n[0] >= checked[id(o)]]
                    if not find_runs(since, o, True, keep=0.99):
                        cue_at[id(o)] = notes[-1][0]
                    checked[id(o)] = notes[-1][0]
                    next_at[id(o)] = notes[-1][0] + gaps.uniform(4, 20)
            of = {id(moved[id(o)][0] if FITKEY else o): cue_at[id(o)] for o in now if not is_pair(o)}
            cues = [of.get(id(m)) for m, g in parts]
            if CUEG:
                on = [c is not None and g > 0 and notes[-1][0] - c < 6 for (m, g), c in zip(parts, cues)]
                extra = [(m, -CUEG) for (m, g), x in zip(parts, on) if x]
                parts = [(m, g + CUEG if x else g) for (m, g), x in zip(parts, on)] + extra
                cues = cues + [None] * len(extra)

        best = None
        # under a second of music left to play, 4 tries at once would make it run out
        k = TRIES if (RETRY or KICK) and now and not PLACE and (ahead is None or ahead > 1) else 1
        if (EVEN and force is None or bar is not None) and (ahead is None or ahead > 1):
            k = TRIES
        due = [o for o in now if not is_pair(o) and id(o) not in landed and notes[-1][0] - cue_at.get(id(o), -99) < 8] if LAND else []
        if due and (ahead is None or ahead > 1):
            k = LAND if any(notes[-1][0] - cue_at[id(o)] >= LATE for o in due) else min(LAND, 8)
        fitted = lambda o: moved[id(o)][0] if FITKEY else o
        aim = [fitted(o) for o in due] if FINISH and DUE else [fitted(o) for o in now if not is_pair(o)] if FINISH else None
        track = [fitted(o) for o in now if not is_pair(o)] if EASE else None
        stuck = set()
        if LOOP:
            recent = [x for x in notes if x[0] > notes[-1][0] - 10]
            for o in now:
                if not is_pair(o) and len({round(min(recent[j][0] for j in r), 1) for r in find_runs(recent, fitted(o), True, keep=0.99)}) >= 3:
                    stuck.add(id(fitted(o)))
            parts = [(m, 0.0 if id(m) in stuck else g) for m, g in parts]
            aim = [m for m in aim if id(m) not in stuck] if aim is not None else None
        if HUSH:
            resting = {id(fitted(o)) for o in now if not is_pair(o) and notes[-1][0] - done_at.get(id(o), -99) < HUSH}
            parts = [(m, min(g, 1.0) if id(m) in resting else g) for m, g in parts]
        if BATCH and (SPACE or FADE):
            gens = generate_mix(model, tok, mel, parts, cfg, max_new_tokens=CHUNK, min_p=MIN_P, none_model=None if FAR else BASE, dry=dry, far=FAR, far_model=BASE if FAR_BASE else None, pitch_only=PITCH, steady=STEADY, fine=FITTEMPO and bool(now), force=force, calm=CALM, busy=busy, high=BELOW, sync=SYNC, cues=cues, finish=FINISH, aim=aim, track=track, ease=EASE, chord=CHORD, under=UNDER, sung=[x for x in sung if x[1] > notes[-1][0]] + (force or []), n=k, boost=boost, lock=lock, bass=BASS, want=want, temperature=TEMP)
        cands = []
        for tries in range(k):
            if FAIR and not BATCH:
                torch.manual_seed(seed * 100000 + i * 10 + tries)
            if BATCH and (SPACE or FADE):
                gen = gens[tries] if k > 1 else gens
            elif SPACE or FADE:
                gen = generate_mix(model, tok, mel, parts, cfg, max_new_tokens=CHUNK, min_p=MIN_P, none_model=None if FAR else BASE, dry=dry, far=FAR, far_model=BASE if FAR_BASE else None, pitch_only=PITCH, steady=STEADY, fine=FITTEMPO and bool(now), force=force, calm=CALM, busy=busy, high=BELOW, sync=SYNC, cues=cues, finish=FINISH, aim=aim, track=track, ease=EASE, chord=CHORD, under=UNDER, sung=[x for x in sung if x[1] > notes[-1][0]] + (force or []), boost=boost, lock=lock, bass=BASS, want=want, temperature=TEMP)
            else:
                gen = generate_guided(model, tok, mel, motifs, cfg, max_new_tokens=CHUNK, guidance=GUIDANCE, neg_list=neg, pitch_only=PITCH, temperature=TEMP)
            new = new_notes(tok, ctx, gen)
            cands.append(new)

            bad = repeats(notes, new, singles(motifs), off) if RETRY and now and new else 0
            if SAMEY and new and going_round(notes, new):
                bad += 1
            if stuck and new:
                recent = [x for x in notes if x[0] > notes[-1][0] - 4] + new
                bad += sum(any(max(recent[j][0] for j in r) >= new[0][0] for r in find_runs(recent, fitted(o), True, keep=0.99)) for o in now if not is_pair(o) and id(fitted(o)) in stuck)
            found = {id(o) for o, m in zip(now, singles(motifs)) if id(o) in waiting and new and shows_up(notes, new, m)} if KICK else set()
            missing = len(waiting) - len(found) if KICK else 0

            # how far its notes/s is from the opening's, either way
            dist = abs(math.log(len(new) / max(max(n[0] for n in new) - notes[-1][0], 0.2) / busy)) if k > 1 and EVEN and new else 0

            fits = {id(o): lands(notes, new, fitted(o), cue_at[id(o)]) for o in due} if new else {}
            got = {x for x, v in fits.items() if v is not None}
            if due:
                missing = len(due) - len(got)
                # closest to the music keeping its pace, then how busy
                dist = (sum(abs(math.log(max(v, 0.01))) for v in fits.values() if v is not None), dist)
                if PROG:
                    dist = (-sum(started(notes, new, fitted(o), cue_at[id(o)]) for o in due if id(o) not in got) if new else 0, dist)

            # fewest repeats first, then the one that plays the new motif
            if best is None or (bad, missing, dist) < best[0]:
                best = ((bad, missing, dist), new, tries, found, got)
            if bad == 0 and missing == 0 and not (EVEN and k > 1):
                break
        ran = tries + 1
        (bad, missing, dist), new, tries, found, got = best
        landed |= got
        if HUSH and new:
            for o in now:
                if not is_pair(o):
                    recent = [x for x in notes if x[0] > notes[-1][0] - 8] + new
                    if any(max(recent[j][0] for j in r) >= new[0][0] for r in find_runs(recent, o, True, keep=0.99)):
                        done_at[id(o)] = notes[-1][0]
        cue = None
        if bar is not None and any(cands):
            m = singles(motifs)[0]
            ok = [c for c in cands if c]
            # the key gets picked again every time it comes back, the music moves around. the model picks from the 3 that fit best
            forms = [fit_key(notes, now[0], k)[0] for k in keys(notes, now[0], 3)] if FITKEY else [m]
            cue, at = cue_scores(model, tok, cfg, m, [notes + c for c in ok], forms)
            j = max(range(len(ok)), key=lambda j: max(cue[j]))
            seen.append(max(cue[j]))
            if max(cue[j]) >= bar:
                f = max(range(len(forms)), key=lambda f: cue[j][f])
                new, tries = ok[j], cands.index(ok[j])
                queue = put(forms[f], at[j], notes + new)
                owner, said[id(now[0])] = id(now[0]), at[j]
        waiting -= found

        # the forced notes come back out like any other note, the ones the music got to leave the queue
        placed = []
        while force and queue:
            x = next((x for x in new if x[2] == queue[0][2] and abs(x[0] - queue[0][0]) < 0.04), None)
            if x is None:
                break
            x.append(queue.pop(0)[4])
            placed.append(x)
        if not new:
            break
        # a motif note the music already went past never goes in late
        queue = [q for q in queue if q[0] > max(n[0] for n in new) - 0.04]
        if LEAD and now:
            lead(notes, new, singles(motifs), placed)
        if LEVEL:
            vs = sorted(n[3] for n in notes[-80:] + new)
            f = min(max(v0 / max(vs[len(vs) // 2], 1), 1.0), 2.0)
            for n in new:
                if len(n) == 4:
                    n.append(n[3])
                n[4] = min(int(n[4] * f), 127)
        # a 6th number marks the motif notes that got put in, so the page can light up exactly those
        for x in placed:
            x.append(1)
        sung += placed

        chunks.append({"start": min(n[0] for n in new), "placed": placed, "motifs": len(motifs), "new": len(new), "shifts": shifts, "tries": tries + 1, "ran": ran, "repeats": bad, "missing": missing, "gone": len(gone) if CUTAWAY else 0, "dry": dry, "boost": boost, "cue": cue, "bar": bar})
        if timed:
            chunks[-1]["label"] = lab
        notes += new

    return notes, gen_start, chunks


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    if CKPT != "base":
        model.load_state_dict(torch.load(CKPT))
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
    tag = f"_g{GUIDANCE:g}{'_neg' if NEG else ''}{'_full' if FULL else ''}{'_long' if LONG else ''}{'_exact' if EXACT else ''}{'_pitch' if PITCH else ''}{'_chunk' + str(CHUNK) if CHUNK != 60 else ''}{'_ctx%g' % CTX if CTX else ''}{'_space' if SPACE else ''}{'_fade' if FADE else ''}{'_keys' if KEYS else ''}{'_fitkey' if FITKEY else ''}{'_minp' if MIN_P else ''}{'_short' if SHORT else ''}{'_thirty' if THIRTY else ''}{'_aria' if ARIA else ''}{'_away' if AWAY else ''}{'_handover' if HANDOVER else ''}{'_retry' if RETRY else ''}{'_morph' if MORPH else ''}{'_kick' if KICK else ''}{'_tunes' if TUNES else ''}{'_fair' if FAIR else ''}{'_test' if TEST else ''}{'_lean' if LEAN else ''}{'_cutaway' if CUTAWAY else ''}{'_dry%g' % DRY if DRY else ''}{'_far%g' % FAR if FAR else ''}{'_farbase' if FAR_BASE else ''}{'_steady%g' % STEADY if STEADY else ''}{'_lock' if LOCK else ''}{'_bass%g' % BASS if BASS else ''}{'_batch' if BATCH else ''}{'_secs%g' % SECS if SECS else ''}{'_boost%g' % BOOST if BOOST else ''}"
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
