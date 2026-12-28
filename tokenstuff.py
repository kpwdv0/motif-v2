import bisect
import csv
import os
import pickle
import random
import sys
import tempfile
import time

import pretty_midi
import torch
import torch.nn.functional as F
from ariautils.midi import MidiDict
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import DynamicCache

from doingstuff import loadnotes, skyline_melody, find_motifs, is_periodic, too_samey

# motifs as tokens instead of cross attention. a sequence looks like
#   [motif 1] [motif 2] ... [context] [target]
# every motif is its own tiny aria piece (<S> notes <E>), then the context+target is a normal piece.
# no new tokens and no new layers, the loss only counts the target

IGNORE = -100
PAD_ID = 2
MOTIF_LEN = 7

MODEL = "loubb/aria-medium-base"
REV = "5a1ef36c5007ee10fbe57d61d96725a7244bd2b2"

CFG = {
    "context_seconds": 10.0,
    "target_seconds": 2.0,
    "motif_len": MOTIF_LEN,
    "min_context_seconds": 1.0,
    "max_motifs": 3,
    "motif_cut_prob": 0.75,  # how often the cut is put right before a motif
    "motif_drop_max": 1.0,  # each example drops uniform(0, this) of its motifs
    "max_seq_len": 1024,
    "transpose_prob": 0.0,  # chance a prefix motif gets moved to another key
    "fresh": False,  # only use motifs that aren't already somewhere in the context
    "motif_weight": 1.0,  # extra loss weight on the target tokens that play a prefix motif
    "full_context": False,  # context is all of the piano, not just the melody
    "handover": False,  # prefix motifs go in the order they get played, and some cuts have one motif then another
    "variations": False,  # half the cuts go where a motif comes back changed, the prefix still gets the original
    "cues": False,  # a cue token right before every spot a prefix motif starts, so live the user can say when
    "whole": False,  # with lead, the whole return fits in the target, so a cue is always followed by all of the motif
    "under": 1.0,
    "fill": 0.0,  # only keep returns where the other notes kept going at least this share of their rate before, so it never learns to drop out for a motif  # loss weight on the other notes that start while a return plays, so it keeps the music going under it
    "topw": False,  # extra motif weight only on returns that are the top line
    "clear": False,  # only train on spots where the motif is the top line and as loud as what's under it, buried ones teach it to hide the motif
    "lead": 0.0,  # with cues, the cue goes this many seconds (give or take 0.5) before the motif starts, so the model has time to lead into it
    "attn": 0.0,  # weight on the loss that makes some heads look at the prefix note a motif note copies
}

# which heads the attention loss trains, only a few in the last two layers
ATTN_LAYERS = (14, 15)
ATTN_HEADS = [0, 1, 2, 3]

# aria never sees these in piano music, so they're free to mean "play prefix motif k now"
CUES = [("prefix", "instrument", "brass"), ("prefix", "instrument", "reed"), ("prefix", "instrument", "pipe")]


def notes_to_ids(notes, tokenizer, add_eos=False):
    midi = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    offset = notes[0][0]

    for n in notes:
        vel = n[3] if len(n) > 3 else 80
        inst.notes.append(pretty_midi.Note(velocity=int(vel), pitch=int(n[2]), start=n[0] - offset, end=n[1] - offset))
    midi.instruments.append(inst)

    with tempfile.NamedTemporaryFile(suffix=".midi", delete=False) as tmp:
        tmp_path = tmp.name
    midi.write(tmp_path)

    try:
        midi_dict = MidiDict.from_midi(tmp_path)
    finally:
        os.remove(tmp_path)

    # skip the hf wrapper, it always adds a random <D> token which makes runs not match
    t = tokenizer._tokenizer
    return t.encode(t.tokenize(midi_dict, add_dim_tok=False, add_eos_tok=add_eos))


def load_pieces(maestro_root, csv_path, split, cache_path=None, max_pieces=None):
    # takes a few minutes so it gets cached
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            pieces = pickle.load(f)
        return pieces[:max_pieces] if max_pieces else pieces

    with open(csv_path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]

    pieces = []
    for row in rows[:max_pieces]:
        try:
            raw = [(float(s), float(e), int(p), int(v)) for s, e, p, v in loadnotes(os.path.join(maestro_root, row["midi_filename"]))]
            melody = [(float(s), float(e), int(p)) for s, e, p in skyline_melody(raw)]
            motifs = find_motifs(melody, window_size=6)
        except Exception as e:
            print(f"skipping {row['midi_filename']}: {e}")
            continue

        pieces.append({"key": row["midi_filename"], "raw": raw, "melody": melody, "motifs": motifs})

    # written under another name first so a second run waiting on the file never reads half of it
    if cache_path and not max_pieces:
        with open(cache_path + ".tmp", "wb") as f:
            pickle.dump(pieces, f)
        os.replace(cache_path + ".tmp", cache_path)

    return pieces


def in_context(positions, times, cut, cfg):
    # does this pattern already show up in the context window
    return any(cut - cfg["context_seconds"] <= times[q] < cut for q in positions)


def sample_window(piece, cfg, tokenizer, rng, need_motifs=False):
    """picks a cut, returns the context/target tokens and the motifs in the target. None if it doesn't work out"""
    melody, raw, motifs = piece["melody"], piece["raw"], piece["motifs"]
    if len(melody) < cfg["motif_len"] + 2:
        return None

    times = [n[0] for n in melody]
    lo = times[0] + cfg["min_context_seconds"]
    hi = times[-1]
    if lo >= hi:
        return None

    lens = piece.get("lens", {})
    ln = lambda k: lens.get(k, cfg["motif_len"])
    ok = (lambda p: p in piece["clear"]) if cfg["clear"] else (lambda p: True)
    spots = [p for k, ps in motifs.items() for p in ps if p + ln(k) <= len(melody) and ok(p)]

    # fresh = the spot has to be the first time the pattern shows up in the last context_seconds
    if cfg["fresh"]:
        spots = [p for k, ps in motifs.items() for p in ps
                 if p + ln(k) <= len(melody) and ok(p) and not in_context(ps, times, times[p] - 0.01, cfg)]

    # handover = half the time pick a spot where a different motif starts within a few seconds after this one
    if spots and cfg["handover"] and rng.random() < 0.5:
        owner = {p: k for k, ps in motifs.items() for p in ps}
        pairs = [p for p in spots if any(owner.get(q) != owner[p] and 1.0 < times[q] - times[p] < cfg["target_seconds"] - 1.5
                                         for q in spots)]
        spots = pairs or spots

    # variations = the music plays a changed version of the motif, so the model learns to vary it instead of copying
    varied = piece.get("variations", {}) if cfg["variations"] else {}
    if varied and rng.random() < 0.5:
        vspots = [i for k, vs in varied.items() for i, _ in vs
                  if i + ln(k) <= len(melody) and ok(i) and not (cfg["fresh"] and in_context(motifs[k], times, times[i] - 0.01, cfg))]
        spots = vspots or spots

    cut = None
    if spots and (need_motifs or rng.random() < cfg["motif_cut_prob"]):
        p = rng.choice(spots)
        if cfg["lead"]:
            # it starts 0.5 to 4 s into the target, so the cue before it is mostly near the cut and the lead in gets trained
            hi = min(4.0, cfg["target_seconds"] - 1)
            if cfg["whole"]:
                L = next((ln(k) for k, ps in motifs.items() if p in ps), cfg["motif_len"])
                hi = min(hi, cfg["target_seconds"] - (times[min(p + L, len(times)) - 1] - times[p]) - 0.2)
            cut = times[p] - rng.uniform(0.5, max(0.5, hi))
        else:
            cut = times[p] - rng.uniform(0, 0.5 if cfg["handover"] else cfg["target_seconds"] * 0.5)
    if cut is None:
        cut = rng.uniform(lo, hi)
    cut = min(max(cut, lo), hi)

    source = raw if cfg["full_context"] else melody
    context = [n for n in source if cut - cfg["context_seconds"] <= n[0] < cut]
    target = [n for n in raw if cut <= n[0] < cut + cfg["target_seconds"]]
    if len(context) < 2 or len(target) < 2:
        return None

    # each one is (what goes in the prefix, what the music actually plays), the same unless it's a variation
    cands = []
    for key, ps in motifs.items():
        if cfg["fresh"] and in_context(ps, times, cut, cfg):
            continue
        L = ln(key)
        # with whole a return only counts (and only gets a cue) if all of it is in the window
        fits = lambda p: not cfg["whole"] or times[p] < cut or times[p + L - 1] < cut + cfg["target_seconds"]
        inside = lambda p: p + L <= len(melody) and cut <= times[p] < cut + cfg["target_seconds"] and fits(p)

        # every spot it starts in the window, for cues
        seen = [p for p in ps + [i for i, _ in varied.get(key, [])] if p + L <= len(melody) and ok(p) and cut - cfg["context_seconds"] <= times[p] < cut + cfg["target_seconds"] and fits(p)]
        starts = [(melody[p][2], times[p]) for p in seen]

        exact = [p for p in ps if inside(p) and ok(p)]
        if exact:
            cands.append((melody[exact[0]:exact[0] + L], melody[exact[0]:exact[0] + L], starts, exact[0] in piece["clear"]))
            continue

        changed = [i for i, _ in varied.get(key, []) if inside(i) and ok(i)]
        if changed:
            # the prefix gets the first time it's played clearly
            src = next((q for q in ps if ok(q)), ps[0])
            cands.append((melody[src:src + L], melody[changed[0]:changed[0] + L], starts, changed[0] in piece["clear"]))

    # handover keeps them in the order they get played, so the prefix says what comes first
    if cfg["handover"]:
        cands.sort(key=lambda c: c[1][0][0])
    else:
        rng.shuffle(cands)
    cands = cands[:cfg["max_motifs"]]
    if need_motifs and not cands:
        return None

    ids = tokenize_window(context, target, tokenizer)
    if ids is None:
        return None

    return {"context": ids[0], "target": ids[1], "cut": cut, "offset": context[0][0], "context_notes": context, "target_notes": target,
            "motif_cands": [c[0] for c in cands], "motif_played": [c[1] for c in cands], "motif_starts": [c[2] for c in cands], "motif_clear": [c[3] for c in cands]}


def tokenize_window(context, target, tokenizer):
    try:
        context_ids = notes_to_ids(context, tokenizer)
        full_ids = notes_to_ids(context + target, tokenizer)
    except Exception:
        return None

    # the target has to start right where the context ends
    if full_ids[:len(context_ids)] != context_ids or len(full_ids) == len(context_ids):
        return None

    return torch.tensor(context_ids), torch.tensor(full_ids[len(context_ids):])


def put_cues(ids, marks, tokenizer, split=None):
    """marks = (k, seconds from the first note, pitch or None). the cue goes right before the note with that pitch at that time,
    or with no pitch before the first note at or after the time. returns the new ids and where split ended up"""
    toks = tokenizer._tokenizer.decode(ids)
    vocab = tokenizer.get_vocab()
    left = sorted(marks, key=lambda x: x[1])
    out, at, base = [], None, 0
    for i, t in enumerate(toks):
        if i == split:
            at = len(out)
        if t == "<T>":
            base += 5.0
        elif isinstance(t, tuple) and t[0] == "piano" and i + 1 < len(toks) and isinstance(toks[i + 1], tuple) and toks[i + 1][0] == "onset":
            when = base + toks[i + 1][1] / 1000
            for x in [x for x in left if (x[1] <= when + 0.001 if x[2] is None else x[2] == t[1] and abs(x[1] - when) <= 0.02)]:
                out.append(vocab[CUES[x[0]]])
                left.remove(x)
        out.append(ids[i])
    if at is None:
        at = len(out)
    # live a press lands after everything made so far, so it goes at the end
    out += [vocab[CUES[x[0]]] for x in left if x[2] is None]
    return out, at


def add_cues(window, starts, tokenizer, lead=0.0, rng=None):
    """puts CUES[k] right before the first note of every spot motif k starts, starts = (k, pitch, time).
    with lead it goes lead seconds before instead, before whatever note is there"""
    ids = torch.cat([window["context"], window["target"]]).tolist()
    if lead:
        marks = [(k, s - window["offset"] - (lead + (rng.uniform(-0.5, 0.5) if rng else 0)), None) for k, p, s in starts]
    else:
        marks = [(k, s - window["offset"], p) for k, p, s in starts]
    out, split = put_cues(ids, marks, tokenizer, len(window["context"]))
    return {**window, "context": torch.tensor(out[:split]), "target": torch.tensor(out[split:])}


def strip_cues(ids, tokenizer):
    vocab = tokenizer.get_vocab()
    return ids[~torch.isin(ids, torch.tensor([vocab[c] for c in CUES]))]


def cue_free(target, tokenizer):
    # cues come from the user, so the model never gets trained to make them
    vocab = tokenizer.get_vocab()
    return (~torch.isin(target, torch.tensor([vocab[c] for c in CUES]))).float()


def with_motifs(window, motif_list, tokenizer):
    ids = []
    for notes in motif_list:
        if len(notes) >= 2:
            ids += notes_to_ids(notes, tokenizer, add_eos=True)

    return {"prefix": torch.tensor(ids, dtype=torch.long), "context": window["context"], "target": window["target"]}


def shift_motif(notes, rng, max_shift=6):
    k = rng.choice([s for s in range(-max_shift, max_shift + 1) if s != 0])
    return [(s, e, p + k) for s, e, p in notes]


def make_train_example(piece, cfg, tokenizer, rng):
    window = sample_window(piece, cfg, tokenizer, rng)
    if window is None:
        return None

    # drop some motifs, sometimes all of them, so it still works with none
    drop = rng.uniform(0, cfg["motif_drop_max"])
    keep = [k for k in range(len(window["motif_cands"])) if rng.random() >= drop]
    if cfg["fill"]:
        notes = window["context_notes"] + window["target_notes"]
        def full(m):
            a, b = min(s for s, e, q in m), max(s for s, e, q in m) + 0.3
            mine = {(round(s, 3), q) for s, e, q in m}
            other = [n for n in notes if (round(n[0], 3), n[2]) not in mine]
            before = sum(a - 4 <= n[0] < a for n in other) / 4
            return not before or sum(a <= n[0] < b for n in other) / (b - a) >= cfg["fill"] * before
        keep = [k for k in keep if full(window["motif_played"][k])]
    kept = [window["motif_cands"][k] for k in keep]
    if cfg["cues"]:
        # with lead some spots get no cue, so it still learns to bring a motif back on its own
        starts = [(j, p, t) for j, k in enumerate(keep) for p, t in window["motif_starts"][k] if not cfg["lead"] or rng.random() >= (0.15 if cfg["whole"] else 0.3)]
        window = add_cues(window, starts, tokenizer, cfg["lead"], rng)

    # the extra weight goes on the notes that actually get played, which for a variation aren't the prefix notes
    # the target keeps the piece's key so a moved motif has to get moved back
    played = [window["motif_played"][k] for k in keep]
    # topw keeps buried returns as data but only pushes on the ones played as the top line
    heavy = [window["motif_played"][k] for k in keep if window["motif_clear"][k]] if cfg["topw"] else played
    spans = [(min(s for s, e, q in m), max(s for s, e, q in m)) for m in played if m]
    weights = motif_weights(window, heavy, tokenizer, cfg["motif_weight"], cfg["under"], spans) if cfg["motif_weight"] != 1 or cfg["under"] != 1 else None
    kept = [shift_motif(m, rng) if rng.random() < cfg["transpose_prob"] else m for m in kept]

    ex = with_motifs(window, kept, tokenizer)
    ex["weights"] = weights
    if cfg["attn"]:
        ex["links"] = motif_links(window, played, kept, tokenizer)
    if cfg["cues"]:
        ex["weights"] = (weights if weights is not None else 1) * cue_free(window["target"], tokenizer)
    return ex


def motif_weights(window, motif_list, tokenizer, weight, under=1.0, spans=()):
    """weight per target token, the pitch/onset/dur tokens of notes that belong to a prefix motif get more"""
    ids = torch.cat([window["context"], window["target"]]).tolist()
    toks = tokenizer._tokenizer.decode(ids)
    n_ctx = len(window["context"])
    want = [(p, s - window["offset"]) for m in motif_list for s, e, p in m]
    spans = [(a - window["offset"] - 0.02, b - window["offset"] + 0.02) for a, b in spans]
    res = torch.ones(len(window["target"]))

    # walk the tokens keeping track of time, <T> = 5 more seconds
    base = 0
    for i, t in enumerate(toks):
        if t == "<T>":
            base += 5.0
            continue

        if isinstance(t, tuple) and t[0] == "piano" and i + 1 < len(toks) and isinstance(toks[i + 1], tuple) and toks[i + 1][0] == "onset":
            when = base + toks[i + 1][1] / 1000
            w = weight if any(p == t[1] and abs(s - when) <= 0.02 for p, s in want) else under if any(a <= when <= b for a, b in spans) else 1.0
            if i >= n_ctx and w != 1.0:
                for j in range(i, min(i + 3, len(toks))):
                    if j >= n_ctx:
                        res[j - n_ctx] = w

    return res


def note_spots(ids, tokenizer):
    """(pitch, seconds, index of its pitch token) for every note in a token list"""
    toks = tokenizer._tokenizer.decode(ids)
    res = []
    base = 0
    for i, t in enumerate(toks):
        if t == "<T>":
            base += 5.0
        elif isinstance(t, tuple) and t[0] == "piano" and i + 1 < len(toks) and isinstance(toks[i + 1], tuple) and toks[i + 1][0] == "onset":
            res.append((t[1], base + toks[i + 1][1] / 1000, i))
    return res


def motif_links(window, played, prefix, tokenizer):
    """(target token, prefix token) pairs, each played motif note's pitch token and the same note's pitch token in the prefix"""
    n_ctx = len(window["context"])
    tgt = [x for x in note_spots(torch.cat([window["context"], window["target"]]).tolist(), tokenizer) if x[2] >= n_ctx]
    res = []
    at = 0

    # same order and skipping as with_motifs so the prefix positions line up
    for m, pm in zip(played, prefix):
        if len(pm) < 2:
            continue
        ids = notes_to_ids(pm, tokenizer, add_eos=True)
        src = note_spots(ids, tokenizer)
        # note j of the prefix motif is note j of what gets played, even when it's moved or a variation
        for (s, e, p), (s2, e2, p2) in zip(m, pm):
            a = [i for q, w, i in tgt if q == p and abs(w - (s - window["offset"])) <= 0.02]
            b = [i for q, w, i in src if q == p2 and abs(w - (s2 - pm[0][0])) <= 0.02]
            if a and b:
                res.append((a[0] - n_ctx, at + b[0]))
        at += len(ids)

    return res


def grab_qkv(model, layers=ATTN_LAYERS):
    # sdpa never hands back the attention weights, so keep q and k of a few layers and redo them for the rows the loss needs
    got = {}
    for l in layers:
        def hook(mod, args, out, l=l):
            if mod.training:
                got[l] = out
        model.model.encode_layers[l].mixed_qkv.register_forward_hook(hook)
    return got


def attn_loss(model, got, links, heads=ATTN_HEADS):
    """-log of the attention the chosen heads put on the copied prefix note, links = (row, query, key)"""
    rope = sys.modules[type(model.model).__module__].apply_rotary_emb
    h = model.config.num_attention_heads
    res = []

    for qkv in got.values():
        b, s, _ = qkv.shape
        q, k, _ = qkv.float().chunk(3, -1)
        cs = model.model.freqs_cis[:s].float()
        q = rope(q.reshape(b, s, h, -1).contiguous(), cs)[:, :, heads]
        k = rope(k.reshape(b, s, h, -1).contiguous(), cs)[:, :, heads]

        for r in sorted(set(x[0] for x in links)):
            qi = torch.tensor([x[1] for x in links if x[0] == r], device=q.device)
            ki = torch.tensor([x[2] for x in links if x[0] == r], device=q.device)
            sc = torch.einsum("nhd,shd->nhs", q[r, qi], k[r]) / q.shape[-1] ** 0.5
            sc = sc.masked_fill(torch.arange(s, device=q.device)[None, None] > qi[:, None, None], float("-inf"))
            res.append(-sc.log_softmax(-1).gather(-1, ki[:, None, None].expand(-1, len(heads), 1)))

    return torch.cat(res).mean()


def foreign_motifs(pieces, skip, n, rng, length=MOTIF_LEN):
    # motifs from some other piece, for the wrong motif check
    others = [p for p in pieces if p is not skip and p["motifs"]]

    for _ in range(20):
        piece = rng.choice(others)
        mel, lens = piece["melody"], piece.get("lens", {})
        res = [mel[ps[0]:ps[0] + lens.get(k, length)] for k, ps in piece["motifs"].items() if ps[0] + lens.get(k, length) <= len(mel)]
        rng.shuffle(res)
        if res:
            return res[:n]

    return []


def collate(examples, max_seq_len=1024):
    # if it's too long cut the oldest part of the context, motifs and target always stay
    seqs = []
    starts = []
    wts = []
    links = []

    for ex in examples:
        prefix, context, target = ex["prefix"], ex["context"], ex["target"]
        room = max(max_seq_len - len(prefix) - len(target), 0)
        if room < len(context):
            context = context[len(context) - room:]

        seq = torch.cat([prefix, context, target])
        start = len(prefix) + len(context)
        if start < len(seq):
            # the token before a motif note is the one predicting it, so that's where the looking has to happen
            links += [(len(seqs), start + t - 1, k) for t, k in ex.get("links", []) if start + t < len(seq)]
            seqs.append(seq)
            starts.append(start)
            wts.append(ex.get("weights"))

    if not seqs:
        return None

    longest = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), longest), PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(seqs), longest), dtype=torch.long)
    labels = torch.full((len(seqs), longest), IGNORE, dtype=torch.long)
    weights = torch.ones((len(seqs), longest))

    for i, (seq, start) in enumerate(zip(seqs, starts)):
        input_ids[i, :len(seq)] = seq
        mask[i, :len(seq)] = 1
        labels[i, start:len(seq)] = seq[start:]
        if wts[i] is not None:
            weights[i, start:len(seq)] = wts[i]

    return input_ids, mask, labels, weights, links


def batch_loss(model, batch):
    device = next(model.parameters()).device
    input_ids, mask, labels, weights = [t.to(device) for t in batch[:4]]

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(input_ids, attention_mask=mask)[0]

    loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1),
                           ignore_index=IGNORE, reduction="none")
    loss = (loss * weights[:, 1:].reshape(-1)).sum()
    return loss, (labels[:, 1:] != IGNORE).sum().item()


def find_exact_motifs(melody, length, tol=0.25, min_seconds=0):
    """repeats with the exact same steps between notes and gaps within tol (or 60 ms) of each other.
    min_seconds drops motifs that go by faster than that (fast runs, not really tunes).
    returns {key: positions} like find_motifs"""
    pitches = [n[2] for n in melody]
    onsets = [n[0] for n in melody]
    groups = {}

    for i in range(len(melody) - length + 1):
        steps = tuple(pitches[i + k + 1] - pitches[i + k] for k in range(length - 1))
        if is_periodic(steps) or len(set(steps)) < 2 or too_samey(steps):
            continue
        if onsets[i + length - 1] - onsets[i] < min_seconds:
            continue
        groups.setdefault(steps, []).append(i)

    def gaps(i):
        return [onsets[i + k + 1] - onsets[i + k] for k in range(length - 1)]

    def close(g1, g2):
        return all(abs(x - y) <= max(0.06, tol * max(x, y)) for x, y in zip(g1, g2))

    motifs = {}
    for steps, ps in groups.items():
        # no overlapping repeats
        ps = [p for j, p in enumerate(ps) if j == 0 or p >= ps[j - 1] + length]
        left = list(ps)

        # split by rhythm, every member has to be close to the first one
        while len(left) >= 2:
            first = gaps(left[0])
            same = [p for p in left if close(gaps(p), first)]
            if len(same) >= 2:
                motifs[(steps, left[0])] = same
            left = [p for p in left if p not in same]

    return motifs


def find_variations(melody, motifs, length, tol=0.25, lens=None):
    """spots where a motif comes back changed instead of exact. returns {motif key: [(position, kind)]}.
    kinds: notes (rhythm kept, some notes changed), rhythm (notes kept, rhythm changed),
    longer / shorter (notes kept, everything twice as slow / fast), upside down (every step flipped)"""
    pitches = [n[2] for n in melody]
    onsets = [n[0] for n in melody]

    def steps(i):
        return [pitches[i + k + 1] - pitches[i + k] for k in range(length - 1)]

    def gaps(i):
        return [onsets[i + k + 1] - onsets[i + k] for k in range(length - 1)]

    outer = length

    def close(x, y):
        return abs(x - y) <= max(0.06, tol * max(x, y))

    sign = lambda x: (x > 0) - (x < 0)
    res = {}

    for key, ps in motifs.items():
        # secs motifs each have their own length
        length = (lens or {}).get(key, outer)
        s0, g0 = steps(ps[0]), gaps(ps[0])
        taken = [range(p, p + length) for p in ps]
        found = []

        for i in range(len(melody) - length + 1):
            if any(i in r or i + length - 1 in r for r in taken):
                continue
            s, g = steps(i), gaps(i)
            if too_samey(s):
                continue

            same_steps = sum(a == b for a, b in zip(s, s0)) / len(s0)
            same_contour = sum(sign(a) == sign(b) for a, b in zip(s, s0)) / len(s0)
            same_rhythm = sum(close(a, b) for a, b in zip(g, g0)) / len(g0)
            # changes only at the very start or end are usually just a different pickup note, not a variation
            changed = [k for k in range(len(s)) if s[k] != s0[k]]
            middle = len(changed) >= 2 and any(2 <= k < len(s) - 2 for k in changed)

            kind = None
            if s == [-x for x in s0]:
                kind = "upside down"
            elif s == s0 and all(close(a, 2 * b) for a, b in zip(g, g0)):
                kind = "longer"
            elif s == s0 and all(close(a, b / 2) for a, b in zip(g, g0)):
                kind = "shorter"
            elif s == s0 and same_rhythm < 0.7:
                kind = "rhythm"
            elif middle and same_steps >= 0.5 and same_contour >= 0.75 and same_rhythm >= 0.7:
                kind = "notes"

            if kind:
                found.append((i, kind))
                taken.append(range(i, i + length))

        if found:
            res[key] = found

    return res


def find_timed_motifs(melody, seconds, spread=1.0, max_span=24):
    """exact motifs with any number of notes that last about seconds (give or take spread) and fit in two octaves.
    returns ({key: positions}, {key: note count}), where they overlap the longer one wins"""
    motifs, lens = {}, {}
    taken = set()
    for n in range(24, 3, -1):
        for key, ps in find_exact_motifs(melody, n).items():
            m = melody[ps[0]:ps[0] + n]
            if abs(m[-1][1] - m[0][0] - seconds) > spread or max(x[2] for x in m) - min(x[2] for x in m) > max_span:
                continue
            if all(p in taken for p in ps):
                continue
            motifs[key], lens[key] = ps, n
            for p in ps:
                taken.update(range(p, p + n))
    return motifs, lens


def clear_starts(piece, motif_len, louder=8, busy=3):
    """melody spots where a motif (or a changed version) is the clear tune: nothing higher starts while any of its notes ring,
    it's played louder than the other notes in that time (by louder velocity on average), and at most busy other notes per motif note"""
    melody, raw = piece["melody"], piece["raw"]
    lens = piece.get("lens", {})
    full = {(round(s, 3), p): (e, v) for s, e, p, v in raw}
    raw = sorted(raw)
    ons = [n[0] for n in raw]
    res = set()
    spots = [(p, lens.get(k, motif_len)) for k, ps in piece["motifs"].items() for p in ps]
    spots += [(i, lens.get(k, motif_len)) for k, vs in piece.get("variations", {}).items() for i, _ in vs]
    for i, L in spots:
        m = melody[i:i + L]
        mine = [(round(s, 3), p) for s, e, p in m]
        if len(m) < L or any(x not in full for x in mine):
            continue
        lo, hi = bisect.bisect_left(ons, m[0][0] - 0.05), bisect.bisect_left(ons, max(full[x][0] for x in mine))
        others = [n for n in raw[lo:hi] if (round(n[0], 3), n[2]) not in mine]
        if any(s < n[0] < full[(s, p)][0] and n[2] > p for s, p in mine for n in others):
            continue
        if others and sum(full[x][1] for x in mine) / L < sum(n[3] for n in others) / len(others) + louder:
            continue
        if len(others) > busy * L:
            continue
        res.add(i)
    return res


def relength_motifs(pieces, motif_len, exact=False, variations=False, min_seconds=0, seconds=0):
    # the cache has 7 note motifs, this finds them again at another length
    # seconds = mixed lengths instead, every motif lasts about that long whatever its note count
    for piece in pieces:
        if seconds:
            piece["motifs"], piece["lens"] = find_timed_motifs(piece["melody"], seconds)
        elif exact:
            piece["motifs"] = find_exact_motifs(piece["melody"], motif_len, min_seconds=min_seconds)
        else:
            piece["motifs"] = find_motifs(piece["melody"], window_size=motif_len - 1)

        # slow, takes a while on the train split
        if variations:
            piece["variations"] = find_variations(piece["melody"], piece["motifs"], motif_len, lens=piece.get("lens"))
        piece["clear"] = clear_starts(piece, motif_len)


def make_eval_windows(pieces, cfg, tokenizer, n=400, seed=123):
    # picked once so every model gets scored on the same cuts
    rng = random.Random(seed)
    windows = []
    tries = 0

    while len(windows) < n and tries < n * 40:
        tries += 1
        piece = rng.choice(pieces)
        w = sample_window(piece, cfg, tokenizer, rng, need_motifs=True)
        if w is None:
            continue

        if cfg["cues"]:
            w = add_cues(w, [(k, p, t) for k, ss in enumerate(w["motif_starts"]) for p, t in ss], tokenizer, cfg["lead"])
        w["wrong"] = foreign_motifs(pieces, piece, len(w["motif_cands"]), rng, cfg["motif_len"])
        w["shifted"] = [shift_motif(m, rng) for m in w["motif_cands"]]
        windows.append(w)

    return windows


@torch.no_grad()
def eval_token_model(model, tokenizer, windows, cfg, batch_size=4):
    """loss on the target with the real motifs, none, motifs from another piece, and the real ones moved to another key"""
    model.eval()
    res = {"n": len(windows)}

    for cond in ["motifs", "none", "wrong", "shifted"] + (["nocue"] if cfg["cues"] else []):
        total = 0.0
        count = 0

        for i in range(0, len(windows), batch_size):
            chunk = windows[i:i + batch_size]
            pick = {"motifs": "motif_cands", "wrong": "wrong", "shifted": "shifted", "nocue": "motif_cands"}
            exs = [with_motifs(w, w[pick[cond]] if cond in pick else [], tokenizer) for w in chunk]
            if cond == "nocue":
                # same motifs with the cues taken out, if the cue does something this is worse
                exs = [{**ex, "context": strip_cues(ex["context"], tokenizer), "target": strip_cues(ex["target"], tokenizer)} for ex in exs]
            if cfg["cues"]:
                for ex in exs:
                    ex["weights"] = cue_free(ex["target"], tokenizer)

            batch = collate(exs, cfg["max_seq_len"])
            if batch is None:
                continue

            loss, n = batch_loss(model, batch)
            total += loss.item()
            count += n

        res[cond] = total / max(count, 1)

    res["gap_none"] = res["none"] - res["motifs"]
    res["gap_wrong"] = res["wrong"] - res["motifs"]
    return res


def train_token_model(model, tokenizer, train_pieces, eval_windows, cfg, optimizer, num_epochs=2,
                      examples_per_piece=4, batch_size=4, checkpoint_path="checkpoint_tokens.pt", seed=0):
    # new random cuts every epoch, keeps the epoch with the best loss on the real motifs
    steps_per_epoch = len(train_pieces) * examples_per_piece // batch_size
    scheduler = CosineAnnealingLR(optimizer, T_max=steps_per_epoch * num_epochs)
    params = [p for p in model.parameters() if p.requires_grad]
    got = grab_qkv(model) if cfg["attn"] else None

    best = float("inf")
    history = []

    for epoch in range(1, num_epochs + 1):
        rng = random.Random(seed * 1000 + epoch)
        jobs = [p for p in train_pieces for _ in range(examples_per_piece)]
        rng.shuffle(jobs)

        model.train()
        pending = []
        losses = []
        looks = []
        start = time.time()

        for piece in jobs:
            ex = make_train_example(piece, cfg, tokenizer, rng)
            if ex is None:
                continue

            pending.append(ex)
            if len(pending) < batch_size:
                continue

            batch = collate(pending, cfg["max_seq_len"])
            pending = []
            if batch is None:
                continue

            optimizer.zero_grad()
            loss, n = batch_loss(model, batch)
            total = loss / max(n, 1)
            if got is not None and batch[4]:
                look = attn_loss(model, got, batch[4])
                total = total + cfg["attn"] * look
                looks.append(look.item())
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()

            losses.append(loss.item() / max(n, 1))
            if len(losses) % 50 == 0:
                look = f", attention {sum(looks[-50:]) / max(len(looks[-50:]), 1):.3f}" if got is not None else ""
                print(f"epoch {epoch} step {len(losses)}: loss {sum(losses[-50:]) / 50:.4f}{look}, {(time.time() - start) / len(losses):.2f}s/step", flush=True)

        val = eval_token_model(model, tokenizer, eval_windows, cfg)
        val["epoch"] = epoch
        val["train_loss"] = sum(losses) / max(len(losses), 1)
        history.append(val)
        cue = f", no cue {val['nocue']:.4f}" if "nocue" in val else ""
        print(f"epoch {epoch}: motifs {val['motifs']:.4f}, none {val['none']:.4f}, wrong {val['wrong']:.4f}, shifted {val['shifted']:.4f}{cue}", flush=True)

        if val["motifs"] < best:
            best = val["motifs"]
            torch.save(model.state_dict(), checkpoint_path)
            print(f"saved {checkpoint_path}", flush=True)

    return history


def pick(logits, temperature, min_p):
    # min_p drops tokens way less likely than the best one, guidance can make weird ones too likely
    probs = F.softmax(logits / temperature, dim=-1)
    if min_p:
        probs = torch.where(probs < min_p * probs.max(dim=-1, keepdim=True).values, torch.zeros_like(probs), probs)
    return torch.multinomial(probs, 1)


@torch.no_grad()
def generate_chunk(model, tokenizer, melody, motif_list, cfg, max_new_tokens=60, min_p=0.0):
    # keep the context the same length as in training
    end = melody[-1][0]
    context = [n for n in melody if n[0] > end - cfg["context_seconds"]]

    window = {"context": torch.tensor(notes_to_ids(context, tokenizer)), "target": torch.zeros(0, dtype=torch.long)}
    ex = with_motifs(window, motif_list, tokenizer)
    prompt = torch.cat([ex["prefix"], ex["context"]]).unsqueeze(0).to(next(model.parameters()).device)

    model.eval()
    extra = {"min_p": min_p, "top_k": 0} if min_p else {}
    out = model.generate(prompt, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.9, **extra)
    return out[0, prompt.shape[1]:].tolist()


@torch.no_grad()
def generate_guided(model, tokenizer, melody, motif_list, cfg, max_new_tokens=60, guidance=2.0, temperature=0.9, neg_list=None, pitch_only=False):
    """classifier free guidance on the motif: odds = none + guidance * (with motif - none), 1 is the normal model.
    neg_list swaps "none" for other motifs to push away from (like the one before a switch).
    pitch_only only pushes on note tokens, onsets and durations come from the model with the motif as normal"""
    if not motif_list or guidance == 1:
        return generate_chunk(model, tokenizer, melody, motif_list, cfg, max_new_tokens)

    end = melody[-1][0]
    context = [n for n in melody if n[0] > end - cfg["context_seconds"]]
    device = next(model.parameters()).device

    window = {"context": torch.tensor(notes_to_ids(context, tokenizer)), "target": torch.zeros(0, dtype=torch.long)}
    ex = with_motifs(window, motif_list, tokenizer)
    with_m = torch.cat([ex["prefix"], ex["context"]]).unsqueeze(0).to(device)
    without = ex["context"].unsqueeze(0).to(device)

    if neg_list:
        neg = with_motifs(window, neg_list, tokenizer)
        without = torch.cat([neg["prefix"], neg["context"]]).unsqueeze(0).to(device)

    # two runs side by side, each keeps its own cache
    model.eval()
    cache_m = DynamicCache()
    cache_n = DynamicCache()
    out_m = model(with_m, past_key_values=cache_m, use_cache=True, return_dict=True)
    out_n = model(without, past_key_values=cache_n, use_cache=True, return_dict=True)
    res = []

    is_note = torch.zeros(out_m.logits.shape[-1], dtype=torch.bool, device=device)
    for k, i in tokenizer.get_vocab().items():
        if isinstance(k, tuple) and k[0] == "piano" and i < len(is_note):
            is_note[i] = True

    for _ in range(max_new_tokens):
        lm = out_m.logits[:, -1].float()
        ln = out_n.logits[:, -1].float()
        logits = ln + guidance * (lm - ln)
        if pitch_only:
            logits = torch.where(is_note, logits, lm)

        nxt = torch.multinomial(F.softmax(logits / temperature, dim=-1), 1)
        res.append(nxt.item())
        if nxt.item() == tokenizer.eos_token_id:
            break

        out_m = model(nxt, past_key_values=cache_m, use_cache=True, return_dict=True)
        out_n = model(nxt, past_key_values=cache_n, use_cache=True, return_dict=True)

    return res


def is_pair(m):
    # a list of motifs that go in one prefix together, instead of one motif
    return isinstance(m[0][0], (list, tuple))


def next_in(hist, aim, now):
    """(pitch, ms, tol, which motif) of the note that would carry on a motif the notes in hist (ms, pitch) have started, longest start wins.
    the rest of it goes at the speed the first two notes got played at"""
    best = None
    for w, m in enumerate(aim):
        mo = [(s - m[0][0]) * 1000 for s, e, p in m]
        for t0, p0 in hist:
            o = p0 - m[0][2]
            if o % 12 or now - t0 > 1.4 * mo[-1] + 500:
                continue
            ones = [t for t, p in hist if p == m[1][2] + o and 0.7 * mo[1] - 80 <= t - t0 <= 1.4 * mo[1] + 80]
            if not ones:
                continue
            t1 = min(ones, key=lambda t: abs(t - t0 - mo[1]))
            rate = min(max((t1 - t0) / mo[1], 0.7), 1.4) if mo[1] > 0 else 1.0
            j = 2
            while j < len(m) and any(p == m[j][2] + o and abs(t - t0 - rate * mo[j]) <= max(80, 0.3 * rate * (mo[j] - mo[j - 1])) for t, p in hist):
                j += 1
            if j < len(m):
                tol = max(80, 0.3 * rate * (mo[j] - mo[j - 1]))
                if t0 + rate * mo[j] + tol >= now and (best is None or j > best[0]):
                    best = (j, m[j][2] + o, t0 + rate * mo[j], tol, w)
    return best[1:] if best else None


def pitch_tokens(tokenizer):
    # token id -> pitch for every note token, any velocity
    return {i: k[1] for k, i in tokenizer.get_vocab().items() if isinstance(k, tuple) and k[0] == "piano"}


def dry_penalty(seq, mult, k_min=3, look=400):
    """copy penalty: if the last k pitches showed up before, the pitch that came next there gets mult * 1.75 ** (k - k_min) taken off"""
    pen = {}
    n = len(seq)
    for j in range(max(1, n - look), n):
        # how many pitches before j match the end of seq
        k = 0
        while k < j and k < 20 and seq[j - 1 - k] == seq[n - 1 - k]:
            k += 1
        if k >= k_min:
            pen[seq[j]] = max(pen.get(seq[j], 0), mult * 1.75 ** (k - k_min))
    return pen


def beat_grid(notes):
    """(step, phase) in seconds from the onsets of the last 8 s, None if there isn't a clear beat (rubato bits get left alone)"""
    t0 = notes[0][0]
    on = sorted(set(round(n[0] - t0, 2) for n in notes if n[0] > notes[-1][0] - 8))
    if len(on) < 8:
        return None

    x = torch.zeros(int(on[-1] * 100) + 1)
    x[[int(t * 100) for t in on]] = 1
    x = F.conv1d(x.view(1, 1, -1), torch.ones(1, 1, 5) / 5, padding=2).view(-1)
    x = x - x.mean()
    ac = F.conv1d(x.view(1, 1, -1), x.view(1, 1, -1), padding=len(x) - 1).view(-1)[len(x) - 1:]
    if len(ac) < 120 or ac[0] <= 0:
        return None
    ac = ac / ac[0]
    k = int(ac[25:120].argmax()) + 25
    if ac[k] < 0.3:
        return None

    # grid on half beats, lined up with where the onsets actually land
    step = k / 200
    ang = torch.tensor(on) * 2 * torch.pi / step
    phase = float(torch.atan2(ang.sin().mean(), ang.cos().mean())) * step / (2 * torch.pi)
    return step, phase


def boosted(model, x, cache, n, b):
    """forward where every attention score on the first n tokens (the motif prefix) gets b added, so it looks at the motif more"""
    if not (n and b):
        return model(x, past_key_values=cache, use_cache=True, return_dict=True)

    def hook(mod, args):
        mask = torch.zeros(args[1].shape, dtype=args[0].dtype, device=args[0].device).masked_fill(~args[1], float("-inf"))
        mask[..., :n] += b
        return (args[0], mask) + args[2:]

    hooks = [layer.register_forward_pre_hook(hook) for layer in model.model.encode_layers]
    try:
        return model(x, past_key_values=cache, use_cache=True, return_dict=True)
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def generate_mix(model, tokenizer, melody, parts, cfg, max_new_tokens=60, temperature=0.9, min_p=0.0, none_model=None, dry=0.0, far=0, far_model=None, pitch_only=False, steady=0.0, n=1, boost=0.0, lock=None, bass=0.0, want=0.0, fine=False, force=None, calm=0.0, busy=1.0, under=0.0, sung=None, high=0.0, sync=False, cues=None, finish=0.0, aim=None, track=None, ease=0.0, chord=False):
    """like generate_guided but with a few motifs at their own strength: odds = none + sum of g * (with that motif - none).
    parts is a list of (motif, g), so a fade is just g going down for one and up for the other.
    g below 0 pushes away from the motif. none_model = a different model for the no motif part (like plain aria).
    dry = copy penalty on pitches (see dry_penalty), 0 is off.
    far = the music comes from a run with no motif that looks back this many seconds, the motif parts only add their push on top
    (with that motif - none, both 10 s), so it doesn't start over every chunk. far_model = the model for that run.
    pitch_only = the motif only picks which notes, when they come and how many is left to the part with no motif,
    except right after a note from the motif, then its onset and dur get the full push so the motif keeps its rhythm.
    steady = onsets off the beat of the last 8 s lose up to this much, so the tempo doesn't drift.
    n = this many tries side by side in one batch, gives back a list of them instead of one.
    boost = added to the attention scores on the motif prefix in the runs that push toward a motif (see boosted), 0 is off
    force = notes [start, end, pitch, velocity] (same clock as melody) that go in when the music gets to them, the model plays around them. n=1 only
    calm = once the last 3 s has over 1.3x busy notes/s, onsets sooner than one note at busy's pace after the last one lose up to this much
    under = while a motif note from sung ([start, end, pitch, ...] same clock) sounds, notes a half step, tritone or major 7th off it lose this much, a whole step or minor 7th half
    high = while a motif note from sung sounds, notes higher than a minor 3rd under it lose this much, so it stays the top line and doesn't fight a second tune
    sync = while the motif plays, the model's notes can only start with a motif note or on the beat, up to 3 at a time, so it's chords under a tune and not a second line
    chord = finish only pushes the note once the try's chord at that time has started
    finish = once a try's own notes start a motif from aim (first two notes, any octave, right gap), its next note and that note's onset get this much more,
    the note only once the try's chord at that time has started, so the notes under it still go first (aria writes chords low to high)
    ease = while a try is in the middle of a motif from track (or aim), the motif push drops to this, so the rest of the music keeps going"""
    # no early return when every g is 0, hf generate would sample with its own top k and the chunks wouldn't match
    if cues:
        cues = [c for c, (m, g) in zip(cues, parts) if g != 0]
    parts = [(m, g) for m, g in parts if g != 0]

    end = melody[-1][0]
    # same 600 note cap as run's ctx, or new_notes decodes with a different start and every note lands shifted
    context = [n for n in melody if n[0] > end - cfg["context_seconds"]][-600:]
    device = next(model.parameters()).device
    window = {"context": torch.tensor(notes_to_ids(context, tokenizer)), "target": torch.zeros(0, dtype=torch.long)}

    # one run with no motif and one per motif, each with its own cache
    model.eval()
    pre = [with_motifs(window, m if is_pair(m) else [m], tokenizer)["prefix"] for m, g in parts]
    # cues = one cue time per part or None, the cue only goes in that part's input so guidance pushes on it too
    t0 = context[0][0] if context else 0
    ctxs = [torch.tensor(put_cues(window["context"].tolist(), [(0, c - t0, None)], tokenizer)[0]) if c is not None else window["context"]
            for c in (cues or [None] * len(parts))]
    inputs = [window["context"]] + [torch.cat([p, c]) for p, c in zip(pre, ctxs)]
    models = [none_model or model] + [model] * len(parts)
    lens = [0] + [len(p) if g > 0 else 0 for p, (m, g) in zip(pre, parts)]
    if far:
        inputs.append(torch.tensor(notes_to_ids([n for n in melody if n[0] > end - far], tokenizer)))
        models.append(far_model or model)
        lens.append(0)
    caches = [DynamicCache() for _ in inputs]
    outs = [boosted(mod, x.unsqueeze(0).repeat(n, 1).to(device), c, k, boost) for mod, x, c, k in zip(models, inputs, caches, lens)]
    res = [[] for _ in range(n)]
    done = [False] * n

    if pitch_only:
        is_note = torch.zeros(outs[0].logits.shape[-1], dtype=torch.bool, device=device)
        pitch_of = pitch_tokens(tokenizer)
        is_note[[i for i in pitch_of if i < len(is_note)]] = True

        # pitches the motifs being pushed play (an octave off counts too)
        mine = {n[2] + o for m, g in parts if g > 0 for x in (m if is_pair(m) else [m]) for n in x for o in [-12, 0, 12]}
        follow = torch.zeros(n, dtype=torch.long, device=device)

    # pitches so far for dry, only redone when a new note comes out
    if dry:
        pitch_of = pitch_tokens(tokenizer)
        ids_of = {}
        for i, q in pitch_of.items():
            ids_of.setdefault(q, []).append(i)
        seqs = [[pitch_of[i] for i in window["context"].tolist() if i in pitch_of] for _ in range(n)]
        pens = [dry_penalty(seqs[0], dry)] * n

    if steady or force or calm or under or sync or finish or ease:
        # lock = (step, phase from time 0) taken from the real opening, so the beat can't slowly drift along with the music
        grid = beat_grid(context) if lock is None else (lock[0], (lock[1] - context[0][0]) % lock[0])
        # fine = quarter beats are on the grid too, drawn motifs are mostly 16th notes
        if fine and grid:
            grid = (grid[0] / 2, grid[1])
        vocab = tokenizer.get_vocab()
        on_ids = torch.tensor([i for k, i in vocab.items() if isinstance(k, tuple) and k[0] == "onset"], device=device)
        on_ms = torch.tensor([k[1] for k, i in vocab.items() if isinstance(k, tuple) and k[0] == "onset"], device=device)
        tok_of = {i: k for k, i in vocab.items()}
        seg = [5000 * window["context"].tolist().count(vocab["<T>"])] * n
        last = [None] * n
        # onsets in ms on seg's clock, for calm
        prev = [(context[-1][0] - context[0][0]) * 1000] * n
        ons_at = [[(x[0] - context[0][0]) * 1000 for x in context if x[0] > end - 3] for _ in range(n)]
        if force:
            # a bit before the last note is fine, a lower note of its own can end a chunk right before the motif note goes in
            # the last number is where it was meant to go, it can only move 30 ms from there
            todo = [list(f) + [f[0]] for f in force if f[0] >= context[-1][0] - 0.035]
            keys = [k for k in vocab if isinstance(k, tuple)]
            vels = sorted({k[2] for k in keys if k[0] == "piano"})
            ons = sorted(k[1] for k in keys if k[0] == "onset")
            durs = sorted(k[1] for k in keys if k[0] == "dur")
            near = lambda xs, x: min(xs, key=lambda y: abs(y - x))
            put = [None] * n  # (onset on seg's clock, pitch) of the last forced note

    if (under or high) and sung:
        pitch_of = pitch_tokens(tokenizer)
        pids = torch.tensor(list(pitch_of), device=device)
        pcs = torch.tensor([pitch_of[i] % 12 for i in pitch_of], device=device)
        abs_p = torch.tensor([pitch_of[i] for i in pitch_of], device=device)
        clash = torch.tensor([0, 1, 0.5, 0, 0, 0, 1, 0, 0, 0, 0.5, 1], device=device) * under

    track = track or aim or []
    if (finish or ease) and track:
        by_p = {}
        for i, q in pitch_tokens(tokenizer).items():
            by_p.setdefault(q, []).append(i)
        hist = [[((x[0] - context[0][0]) * 1000, x[2]) for x in context if x[0] > end - 6] for _ in range(n)]
        goal = [next_in(hist[r], track, prev[r]) for r in range(n)]
        aimed = [any(x is m for x in aim or []) for m in track]

    if bass and want:
        # notes below g3 get pushed up when the last 40 notes have less left hand than the real opening had (want),
        # more the further short it is, nothing once it's back, so it isn't a low note on a timer
        bass_of = pitch_tokens(tokenizer)
        low = torch.tensor([i for i, q in bass_of.items() if q < 55], device=device)
        recent = [[bass_of[i] for i in window["context"].tolist() if i in bass_of] for _ in range(n)]

    for _ in range(max_new_tokens):
        ln = outs[0].logits[:, -1].float()
        logits = outs[-1].logits[:, -1].float() if far else ln.clone()
        sc = torch.ones(n, 1, device=device)
        if ease and track:
            for r in range(n):
                if goal[r] is not None:
                    sc[r] = 0
        for (m, g), out in zip(parts, outs[1:]):
            # easing takes the push down to ease, never up
            gr = g * torch.where(sc > 0, sc, torch.full_like(sc, min(1.0, ease / g))) if ease and g > 0 else g
            logits += gr * (out.logits[:, -1].float() - ln)

        if pitch_only and parts:
            # chance of a note at all from the no motif part, which note from the push
            plain = F.log_softmax(outs[-1].logits[:, -1].float() if far else ln, dim=-1)
            notes = F.log_softmax(logits.masked_fill(~is_note, -1e9), dim=-1)
            mixed = torch.where(is_note, torch.logsumexp(plain.masked_fill(~is_note, -1e9), dim=-1, keepdim=True) + notes, plain)
            logits = torch.where(follow[:, None] > 0, logits, mixed)
            follow = (follow - 1).clamp(min=0)

        if dry:
            for r, pen in enumerate(pens):
                for q, amount in pen.items():
                    logits[r, [i for i in ids_of[q] if i < logits.shape[-1]]] -= amount

        if steady and grid:
            step, phase = grid
            t = (torch.tensor(seg, device=device)[:, None] + on_ms) / 1000
            d = torch.remainder(t - phase + step / 2, step) - step / 2
            # within 30 ms is free, a chord note on the same onset as the last note is too
            cost = steady * ((d.abs() - 0.03).clamp(min=0) / 0.05).clamp(max=1)
            for r in range(n):
                if last[r] is not None:
                    cost[r, on_ms == last[r]] = 0
            ok = on_ids < logits.shape[-1]
            logits[:, on_ids[ok]] -= cost[:, ok]

        if bass and want:
            for r in range(n):
                p40 = recent[r][-40:]
                short = max(want - sum(q < 55 for q in p40) / max(len(p40), 1), 0.0) / want
                ok = low < logits.shape[-1]
                logits[r, low[ok]] += bass * short

        if (under or high) and sung:
            ok = pids < logits.shape[-1]
            for r in range(n):
                t = context[0][0] + prev[r] / 1000
                on = [x[2] for x in sung if x[0] - 0.05 <= t < x[1]]
                # the gaps between motif notes count too, or the model fills them with its own tune
                around = [x[2] for x in sung if x[0] - 0.3 <= t < x[1] + 0.3]
                if on or around:
                    cost = torch.stack([clash[(p - pcs) % 12] for p in on]).max(0).values if under and on else torch.zeros_like(abs_p, dtype=torch.float)
                    if around:
                        cost = cost + high * (abs_p > min(around) - 3).float()
                    logits[r, pids[ok]] -= cost[ok]

        if sync and sung:
            ok = on_ids < logits.shape[-1]
            for r in range(n):
                t = context[0][0] + prev[r] / 1000
                if not any(x[0] - 0.3 <= t < x[1] + 0.3 for x in sung):
                    continue
                at = [(x[0] - context[0][0]) * 1000 - seg[r] for x in sung if t - 0.05 <= x[0] < t + 2]
                if grid:
                    step, phase = grid[0] * 1000, grid[1] * 1000
                    g = phase + step * ((prev[r] - phase) // step)
                    at += [g + step * i - seg[r] for i in range(4)]
                at = [a for a in at if prev[r] - seg[r] - 1 <= a < 5000 and sum(abs(b - seg[r] - a) < 30 for b in ons_at[r]) < 3]
                if last[r] is not None and sum(abs(b - seg[r] - last[r]) < 30 for b in ons_at[r]) < 3:
                    at.append(last[r])
                if at:
                    d = torch.stack([(on_ms - a).abs() for a in at]).min(0).values
                    logits[r, on_ids[ok]] -= 1000 * (d[ok] > 30).float()

        if finish and aim:
            ok = on_ids < logits.shape[-1]
            for r in range(n):
                g = goal[r]
                if g is None or not aimed[g[3]]:
                    continue
                pk = tok_of.get(res[r][-1]) if res[r] else None
                if isinstance(pk, tuple) and pk[0] == "piano" and pk[1] == g[0]:
                    logits[r, on_ids[ok]] += finish * ((seg[r] + on_ms[ok] - g[1]).abs() <= g[2]).float()
                elif (abs(prev[r] - g[1]) <= g[2]) if chord else (g[1] - prev[r] <= 600):
                    logits[r, [i for i in by_p.get(g[0], []) if i < logits.shape[-1]]] += finish

        if calm:
            ok = on_ids < logits.shape[-1]
            for r in range(n):
                over = len([a for a in ons_at[r] if a > prev[r] - 3000]) / 3 / busy - 1.3
                if over > 0:
                    gap = (seg[r] + on_ms - prev[r]).clamp(min=0)
                    cost = calm * min(over, 1.0) * (1 - gap / (1000 / busy)).clamp(min=0)
                    logits[r, on_ids[ok]] -= cost[ok]

        nxt = pick(logits, temperature, min_p)
        feed = nxt
        for r, x in enumerate(nxt[:, 0].tolist()):
            if done[r]:
                continue
            if force and todo:
                k = tok_of.get(x)
                t = seg[r] + 5000 if k == "<T>" else seg[r] + k[1] if isinstance(k, tuple) and k[0] == "onset" else None
                when = context[0][0] + t / 1000 if t is not None else None
                pk = tok_of.get(res[r][-1]) if res[r] else None
                below = k != "<T>" and isinstance(pk, tuple) and pk[0] == "piano" and pk[1] < todo[0][2]
                if when is not None and abs(when - todo[0][-1]) <= 0.03 and below:
                    # aria lists notes that start together low to high, so its own lower note right at the motif note stays
                    # and the motif note goes in after it on the same onset, same order as everything it learned from
                    todo[0][0] = when
                elif when is not None and when >= todo[0][0] - 0.005:
                    # it wants to go past the next forced note, so its note gets taken back and the forced one goes in first
                    if k != "<T>":
                        res[r].pop()
                        for c in caches:
                            c.crop(c.get_seq_length() - 1)
                    ids, t0 = [], todo[0][0]
                    while todo and todo[0][0] <= t0 + 0.01:
                        a, b, p, v = todo.pop(0)[:4]
                        ms = max((a - context[0][0]) * 1000, prev[r]) - seg[r]
                        while ms >= 5000:
                            ids.append(vocab["<T>"])
                            seg[r] += 5000
                            ms -= 5000
                        last[r] = near(ons, max(ms, 0))
                        prev[r] = seg[r] + last[r]
                        ons_at[r].append(prev[r])
                        ids += [vocab[("piano", p, near(vels, v))], vocab[("onset", last[r])], vocab[("dur", near(durs, (b - a) * 1000))]]
                        put[r] = (prev[r], p)
                    res[r] += ids
                    feed = torch.tensor([ids], device=device)
                    continue
            if force and put[r]:
                k = tok_of.get(x)
                pk = tok_of.get(res[r][-1]) if res[r] else None
                if isinstance(k, tuple) and k[0] == "onset" and seg[r] + k[1] == put[r][0] and isinstance(pk, tuple) and pk[0] == "piano" and pk[1] < put[r][1] and ("onset", k[1] + 10) in vocab:
                    # a lower note on the same onset after the forced one is out of aria's order, 10 ms later keeps the note it picked
                    x = vocab[("onset", k[1] + 10)]
                    feed = torch.tensor([[x]], device=device)
            res[r].append(x)
            if steady or force or calm or under or sync or finish or ease:
                k = tok_of.get(x)
                if k == "<T>":
                    seg[r] += 5000
                    last[r] = None
                elif isinstance(k, tuple) and k[0] == "onset":
                    last[r] = k[1]
                    prev[r] = seg[r] + k[1]
                    ons_at[r].append(prev[r])
                    pk = tok_of.get(res[r][-2]) if len(res[r]) > 1 else None
                    if (finish or ease) and track and isinstance(pk, tuple) and pk[0] == "piano":
                        hist[r] = [h for h in hist[r] if h[0] > prev[r] - 6000] + [(prev[r], pk[1])]
                        goal[r] = next_in(hist[r], track, prev[r])
            if pitch_only and pitch_of.get(x) in mine:
                follow[r] = 2
            if bass and want and x in bass_of:
                recent[r].append(bass_of[x])
            if dry and x in pitch_of:
                seqs[r].append(pitch_of[x])
                pens[r] = dry_penalty(seqs[r], dry)
            done[r] = x == tokenizer.eos_token_id
        if all(done):
            break

        outs = [boosted(mod, feed, c, k, boost) for mod, c, k in zip(models, caches, lens)]

    return res[0] if n == 1 else res
