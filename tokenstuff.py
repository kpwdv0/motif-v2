import csv
import os
import pickle
import random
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
}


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

    if cache_path and not max_pieces:
        with open(cache_path, "wb") as f:
            pickle.dump(pieces, f)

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

    spots = [p for ps in motifs.values() for p in ps if p + cfg["motif_len"] <= len(melody)]

    # fresh = the spot has to be the first time the pattern shows up in the last context_seconds
    if cfg["fresh"]:
        spots = [p for ps in motifs.values() for p in ps
                 if p + cfg["motif_len"] <= len(melody) and not in_context(ps, times, times[p] - 0.01, cfg)]

    # handover = half the time pick a spot where a different motif starts within a few seconds after this one
    if spots and cfg["handover"] and rng.random() < 0.5:
        owner = {p: k for k, ps in motifs.items() for p in ps}
        pairs = [p for p in spots if any(owner.get(q) != owner[p] and 1.0 < times[q] - times[p] < cfg["target_seconds"] - 1.5
                                         for q in spots)]
        spots = pairs or spots

    cut = None
    if spots and (need_motifs or rng.random() < cfg["motif_cut_prob"]):
        p = rng.choice(spots)
        cut = times[p] - rng.uniform(0, 0.5 if cfg["handover"] else cfg["target_seconds"] * 0.5)
    if cut is None:
        cut = rng.uniform(lo, hi)
    cut = min(max(cut, lo), hi)

    source = raw if cfg["full_context"] else melody
    context = [n for n in source if cut - cfg["context_seconds"] <= n[0] < cut]
    target = [n for n in raw if cut <= n[0] < cut + cfg["target_seconds"]]
    if len(context) < 2 or len(target) < 2:
        return None

    cands = []
    for ps in motifs.values():
        if cfg["fresh"] and in_context(ps, times, cut, cfg):
            continue

        for p in ps:
            if p + cfg["motif_len"] <= len(melody) and cut <= times[p] < cut + cfg["target_seconds"]:
                cands.append(melody[p:p + cfg["motif_len"]])
                break

    # handover keeps them in the order they get played, so the prefix says what comes first
    if cfg["handover"]:
        cands.sort(key=lambda m: m[0][0])
    else:
        rng.shuffle(cands)
    cands = cands[:cfg["max_motifs"]]
    if need_motifs and not cands:
        return None

    ids = tokenize_window(context, target, tokenizer)
    if ids is None:
        return None

    return {"context": ids[0], "target": ids[1], "cut": cut, "offset": context[0][0], "context_notes": context, "target_notes": target, "motif_cands": cands}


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
    kept = [m for m in window["motif_cands"] if rng.random() >= drop]

    # the target keeps the piece's key so a moved motif has to get moved back
    weights = motif_weights(window, kept, tokenizer, cfg["motif_weight"]) if cfg["motif_weight"] != 1 else None
    kept = [shift_motif(m, rng) if rng.random() < cfg["transpose_prob"] else m for m in kept]

    ex = with_motifs(window, kept, tokenizer)
    ex["weights"] = weights
    return ex


def motif_weights(window, motif_list, tokenizer, weight):
    """weight per target token, the pitch/onset/dur tokens of notes that belong to a prefix motif get more"""
    ids = torch.cat([window["context"], window["target"]]).tolist()
    toks = tokenizer._tokenizer.decode(ids)
    n_ctx = len(window["context"])
    want = [(p, s - window["offset"]) for m in motif_list for s, e, p in m]
    res = torch.ones(len(window["target"]))

    # walk the tokens keeping track of time, <T> = 5 more seconds
    base = 0
    for i, t in enumerate(toks):
        if t == "<T>":
            base += 5.0
            continue

        if isinstance(t, tuple) and t[0] == "piano" and i + 1 < len(toks) and isinstance(toks[i + 1], tuple) and toks[i + 1][0] == "onset":
            when = base + toks[i + 1][1] / 1000
            if i >= n_ctx and any(p == t[1] and abs(s - when) <= 0.02 for p, s in want):
                for j in range(i, min(i + 3, len(toks))):
                    if j >= n_ctx:
                        res[j - n_ctx] = weight

    return res


def foreign_motifs(pieces, skip, n, rng, length=MOTIF_LEN):
    # motifs from some other piece, for the wrong motif check
    others = [p for p in pieces if p is not skip and p["motifs"]]

    for _ in range(20):
        piece = rng.choice(others)
        mel = piece["melody"]
        res = [mel[ps[0]:ps[0] + length] for ps in piece["motifs"].values() if ps[0] + length <= len(mel)]
        rng.shuffle(res)
        if res:
            return res[:n]

    return []


def collate(examples, max_seq_len=1024):
    # if it's too long cut the oldest part of the context, motifs and target always stay
    seqs = []
    starts = []
    wts = []

    for ex in examples:
        prefix, context, target = ex["prefix"], ex["context"], ex["target"]
        room = max(max_seq_len - len(prefix) - len(target), 0)
        if room < len(context):
            context = context[len(context) - room:]

        seq = torch.cat([prefix, context, target])
        start = len(prefix) + len(context)
        if start < len(seq):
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

    return input_ids, mask, labels, weights


def batch_loss(model, batch):
    device = next(model.parameters()).device
    input_ids, mask, labels, weights = [t.to(device) for t in batch]

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(input_ids, attention_mask=mask)[0]

    loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1),
                           ignore_index=IGNORE, reduction="none")
    loss = (loss * weights[:, 1:].reshape(-1)).sum()
    return loss, (labels[:, 1:] != IGNORE).sum().item()


def find_exact_motifs(melody, length, tol=0.25):
    """repeats with the exact same steps between notes and gaps within tol (or 60 ms) of each other.
    returns {key: positions} like find_motifs"""
    pitches = [n[2] for n in melody]
    onsets = [n[0] for n in melody]
    groups = {}

    for i in range(len(melody) - length + 1):
        steps = tuple(pitches[i + k + 1] - pitches[i + k] for k in range(length - 1))
        if is_periodic(steps) or len(set(steps)) < 2 or too_samey(steps):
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


def relength_motifs(pieces, motif_len, exact=False):
    # the cache has 7 note motifs, this finds them again at another length
    for piece in pieces:
        if exact:
            piece["motifs"] = find_exact_motifs(piece["melody"], motif_len)
        else:
            piece["motifs"] = find_motifs(piece["melody"], window_size=motif_len - 1)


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

        w["wrong"] = foreign_motifs(pieces, piece, len(w["motif_cands"]), rng, cfg["motif_len"])
        w["shifted"] = [shift_motif(m, rng) for m in w["motif_cands"]]
        windows.append(w)

    return windows


@torch.no_grad()
def eval_token_model(model, tokenizer, windows, cfg, batch_size=4):
    """loss on the target with the real motifs, none, motifs from another piece, and the real ones moved to another key"""
    model.eval()
    res = {"n": len(windows)}

    for cond in ["motifs", "none", "wrong", "shifted"]:
        total = 0.0
        count = 0

        for i in range(0, len(windows), batch_size):
            chunk = windows[i:i + batch_size]
            pick = {"motifs": "motif_cands", "wrong": "wrong", "shifted": "shifted"}
            exs = [with_motifs(w, w[pick[cond]] if cond in pick else [], tokenizer) for w in chunk]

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

    best = float("inf")
    history = []

    for epoch in range(1, num_epochs + 1):
        rng = random.Random(seed * 1000 + epoch)
        jobs = [p for p in train_pieces for _ in range(examples_per_piece)]
        rng.shuffle(jobs)

        model.train()
        pending = []
        losses = []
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
            (loss / max(n, 1)).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()

            losses.append(loss.item() / max(n, 1))
            if len(losses) % 50 == 0:
                print(f"epoch {epoch} step {len(losses)}: loss {sum(losses[-50:]) / 50:.4f}, {(time.time() - start) / len(losses):.2f}s/step", flush=True)

        val = eval_token_model(model, tokenizer, eval_windows, cfg)
        val["epoch"] = epoch
        val["train_loss"] = sum(losses) / max(len(losses), 1)
        history.append(val)
        print(f"epoch {epoch}: motifs {val['motifs']:.4f}, none {val['none']:.4f}, wrong {val['wrong']:.4f}, shifted {val['shifted']:.4f}", flush=True)

        if val["motifs"] < best:
            best = val["motifs"]
            torch.save(model.state_dict(), checkpoint_path)
            print(f"saved {checkpoint_path}", flush=True)

    return history


@torch.no_grad()
def pick(logits, temperature, min_p):
    # min_p drops tokens way less likely than the best one, guidance can make weird ones too likely
    probs = F.softmax(logits / temperature, dim=-1)
    if min_p:
        probs = torch.where(probs < min_p * probs.max(dim=-1, keepdim=True).values, torch.zeros_like(probs), probs)
    return torch.multinomial(probs, 1)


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


@torch.no_grad()
def is_pair(m):
    # a list of motifs that go in one prefix together, instead of one motif
    return isinstance(m[0][0], (list, tuple))


def generate_mix(model, tokenizer, melody, parts, cfg, max_new_tokens=60, temperature=0.9, min_p=0.0, none_model=None):
    """like generate_guided but with a few motifs at their own strength: odds = none + sum of g * (with that motif - none).
    parts is a list of (motif, g), so a fade is just g going down for one and up for the other.
    g below 0 pushes away from the motif. none_model = a different model for the no motif part (like plain aria)"""
    parts = [(m, g) for m, g in parts if g != 0]
    if not parts:
        return generate_chunk(none_model or model, tokenizer, melody, [], cfg, max_new_tokens, min_p)

    end = melody[-1][0]
    context = [n for n in melody if n[0] > end - cfg["context_seconds"]]
    device = next(model.parameters()).device
    window = {"context": torch.tensor(notes_to_ids(context, tokenizer)), "target": torch.zeros(0, dtype=torch.long)}

    # one run with no motif and one per motif, each with its own cache
    model.eval()
    inputs = [window["context"]] + [torch.cat([with_motifs(window, m if is_pair(m) else [m], tokenizer)["prefix"], window["context"]]) for m, g in parts]
    models = [none_model or model] + [model] * len(parts)
    caches = [DynamicCache() for _ in inputs]
    outs = [mod(x.unsqueeze(0).to(device), past_key_values=c, use_cache=True, return_dict=True) for mod, x, c in zip(models, inputs, caches)]
    res = []

    for _ in range(max_new_tokens):
        ln = outs[0].logits[:, -1].float()
        logits = ln.clone()
        for (m, g), out in zip(parts, outs[1:]):
            logits += g * (out.logits[:, -1].float() - ln)

        nxt = pick(logits, temperature, min_p)
        res.append(nxt.item())
        if nxt.item() == tokenizer.eos_token_id:
            break

        outs = [mod(nxt, past_key_values=c, use_cache=True, return_dict=True) for mod, c in zip(models, caches)]

    return res
