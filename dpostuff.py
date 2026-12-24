import os
import random
import sys
import tempfile
import time
from collections import Counter

import pretty_midi
import torch
import torch.utils.checkpoint
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from scorestuff import to_midi
from strictstuff import find_runs
from tokenstuff import MODEL, REV, CFG, IGNORE, PAD_ID, load_pieces, relength_motifs, sample_window, with_motifs, collate, notes_to_ids, pick
from yinyang.metrics.inference import score_midi, crop_midi, tokenize_midi, scores_from_embeddings
from yinyang.metrics.tokenization.midi import MidiDict
from yinyang.metrics.scoring import ContinuityMetric

TRIES = 4
NEW = 180
REST = 6.0
FIT_CAP = 0.75
MIN_GAP = 0.5
DENSE = 1.5
SPARSE = 0.75
BETA = 0.3
HOLD = 0.1
LONG = 30.0
CHUNK = 60
SEG = 10.0
# ctx30 = tries and training with 30 s of context, for checkpoint_mixed30
CTX = next((float(a[3:]) for a in sys.argv if a.startswith("ctx")), 0)
PER = 2 if CTX else 6
# placed = the motif goes into the context as the melody first, like the study, and the reward is for bringing it back
# clear = placed, but the reward only counts whole returns minus a scrambled copy's, how clearly they come out as the melody,
# how well the notes under them fit, and it gets docked for density and for moving away from the starting model
CLEAR = "clear" in sys.argv
PLACED = "placed" in sys.argv or CLEAR
SAVE = "dpo_cleartries.pt" if CLEAR else "dpo_placedtries.pt" if PLACED else "dpo_longtries.pt"
GAP = 4.0  # seconds from one return to the next for both to count
MOST = 9.0  # notes/s, over this the reward drops whatever the opening was
KL = 1.0  # per token log prob over the starting model, taken off the reward
DATA = os.environ.get("MOTIF_DATA", os.path.expanduser("~/data"))
ROOT = os.path.join(DATA, "maestro-v3.0.0")


def load_model(ckpt):
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    model.load_state_dict(torch.load(ckpt))
    return model.to("cuda")


def new_notes(tok, ctx_ids, gen, t0):
    def decode(ids):
        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as f:
            path = f.name
        tok.decode(ids).to_midi().save(path)
        try:
            pm = pretty_midi.PrettyMIDI(path)
        finally:
            os.remove(path)
        return sorted([n.start, n.end, n.pitch, n.velocity] for inst in pm.instruments for n in inst.notes)

    before = Counter((round(n[0], 2), n[2]) for n in decode(ctx_ids))
    new = []
    for n in decode(ctx_ids + [t for t in gen if t != tok.eos_token_id]):
        k = (round(n[0], 2), n[2])
        if before[k]:
            before[k] -= 1
            continue
        new.append([n[0] + t0, n[1] + t0, n[2], n[3]])
    return new


def reward(metric, ctx, new, m):
    if len(new) < 5:
        return {"few": True}
    t0 = ctx[-1][0]
    notes = ctx + new
    starts = sorted(min(notes[i][0] for i in r) for r in find_runs(notes, m, True))
    starts = [s for s in starts if s > t0]

    hit = max(0.0, 1 - (starts[0] - t0) / 6) if starts else 0.0
    again = sum(0.5 < b - a < REST for a, b in zip(starts, starts[1:]))
    ratio = len(new) / max(max(n[0] for n in new) - t0, 1.0) / (len(ctx) / max(t0 - ctx[0][0], 1.0))
    dense = 2 * min(max(ratio - DENSE, 0.0), 1.0)

    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as f:
        path = f.name
    try:
        to_midi(notes, path)
        cut = new[0][0] - ctx[0][0]
        fit = 0.0
        if any(new[0][0] - 10 <= n[0] < new[0][0] for n in ctx):
            fit = score_midi(path, metric, segments=[max(cut - 10, 0), cut, cut, cut + 6])["similarity"]
    finally:
        os.remove(path)
    # pretty_midi times are numpy floats, and torch.load won't take those back
    return {"few": False, "hit": float(hit), "fit": float(fit), "again": int(again), "dense": float(dense)}


def total(p, hw, fw):
    if p["few"]:
        return -2.0
    return hw * p["hit"] + fw * min(p["fit"], FIT_CAP) / FIT_CAP - p["again"] - p["dense"]


def make_tries(n, ckpt):
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    model = load_model(ckpt).to(torch.bfloat16).eval()
    metric = ContinuityMetric.from_checkpoint(device="cuda")

    cfg = {**CFG, "full_context": True, "motif_len": 14, "target_seconds": 6.0, "fresh": True}
    pieces = load_pieces(ROOT, os.path.join(ROOT, "maestro-v3.0.0.csv"), "train", os.path.join(DATA, "token-cache-train.pkl"))
    relength_motifs(pieces, 14, True, seconds=3)
    rng = random.Random(7)
    wins, tried, start = [], 0, time.time()

    while tried < n:
        w = sample_window(rng.choice(pieces), cfg, tok, rng, need_motifs=True)
        if w is None:
            continue
        tried += 1
        m = [tuple(x) for x in w["motif_cands"][0]]
        ex = with_motifs(w, [m], tok)
        prompt = torch.cat([ex["prefix"], ex["context"]]).unsqueeze(0).repeat(TRIES, 1).cuda()

        with torch.no_grad():
            out = model.generate(prompt, max_new_tokens=NEW, do_sample=True, temperature=0.9)[:, prompt.shape[1]:].tolist()
        ctx = [list(x) for x in w["context_notes"]]
        tries = []
        for gen in out:
            if tok.eos_token_id in gen:
                gen = gen[:gen.index(tok.eos_token_id) + 1]
            tries.append((reward(metric, ctx, new_notes(tok, ex["context"].tolist(), gen, ctx[0][0]), m), gen))

        wins.append({"prefix": ex["prefix"], "context": ex["context"], "tries": tries})
        if tried % 50 == 0:
            rs = [total(p, 2, 2) for w in wins[-50:] for p, _ in w["tries"]]
            print(f"{tried} windows, reward {sum(rs) / len(rs):.2f}, {(time.time() - start) / tried:.1f}s/window", flush=True)
            torch.save(wins, "dpo_tries.pt")
    torch.save(wins, "dpo_tries.pt")
    print(f"saved {len(wins)} windows", flush=True)


@torch.no_grad()
def sample(model, prompts, n, temperature=0.9):
    longest = max(len(p) for p in prompts)
    x = torch.full((len(prompts), longest), PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(prompts), longest), dtype=torch.long)
    for i, p in enumerate(prompts):
        x[i, longest - len(p):] = p
        mask[i, longest - len(p):] = 1
    x, mask = x.cuda(), mask.cuda()
    cache = DynamicCache()
    out = []
    for _ in range(n):
        logits = model(x, attention_mask=mask, past_key_values=cache, use_cache=True)[0][:, -1]
        x = pick(logits.float(), temperature, 0.0)
        out.append(x)
        mask = torch.cat([mask, torch.ones_like(x)], 1)
    return torch.cat(out, 1).tolist()


def segs(metric, notes, t0):
    """consistency and diversity over the three 10 s pieces after t0, None if one of them is empty"""
    if any(not any(t0 + a <= n[0] < t0 + a + SEG for n in notes) for a in (0, SEG, 2 * SEG)):
        return None
    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as f:
        path = f.name
    keep = [n for n in notes if t0 <= n[0] < t0 + LONG]
    off = keep[0][0] - t0
    try:
        to_midi(keep, path)
        midi = MidiDict.from_midi(path)
    finally:
        os.remove(path)
    limit = metric.model.config.max_length
    emb = metric.embed([tokenize_midi(crop_midi(midi, max(a - off, 0), a + SEG - off), metric.tokenizer)[:limit] for a in (0, SEG, 2 * SEG)], batch_size=3)
    s = scores_from_embeddings(emb)
    return {"cons": s["consistency"], "div": s["diversity"]}


def long_reward(metric, ctx, new, m):
    t0 = ctx[-1][0]
    if len(new) < 5 or max(n[0] for n in new) - t0 < 2 * SEG:
        return {"few": True}
    notes = ctx + new
    starts = sorted(min(notes[i][0] for i in r) for r in find_runs(notes, m, True))
    starts = [s for s in starts if s > t0]

    hit = max(0.0, 1 - (starts[0] - t0) / 6) if starts else 0.0
    again = sum(0.5 < b - a < REST for a, b in zip(starts, starts[1:]))
    if PLACED:
        # any key, and most of it is enough so changed versions count too. returns closer than 2 s are one return
        # every note at the same pitch is just a copy, that gets half
        back, got = [], 0
        for r in sorted(find_runs(notes, m, True), key=lambda r: min(notes[i][0] for i in r)):
            a = min(notes[i][0] for i in r)
            if a > t0 + 1 and (not back or a - back[-1] >= 2):
                back.append(a)
                got += 0.5 if len(r) == len(m) and notes[r[0]][2] == m[0][2] else 1
        hit, again = min(got, 3) / 3, 0
    ratio = len(new) / max(max(n[0] for n in new) - t0, 1.0) / (len(ctx) / max(t0 - ctx[0][0], 1.0))
    # too sparse is punished too, grpo run 1 got its consistency up by playing half as many notes
    dense = 2 * min(max(ratio - DENSE, 0.0) + 4 * max(SPARSE - ratio, 0.0), 1.0)
    s = segs(metric, new, t0)
    if s is None:
        return {"few": True}
    return {"few": False, "hit": float(hit), "again": int(again), "dense": float(dense), "ratio": float(ratio), **s}


def returns(notes, m, t0):
    # whole statements in any key after the placed one, at least GAP apart, up to 3
    got = []
    for r in sorted(find_runs(notes, m, True, keep=0.99), key=lambda r: min(notes[i][0] for i in r)):
        a = min(notes[i][0] for i in r)
        if a > t0 + 1 and (not got or a - min(notes[i][0] for i in got[-1]) >= GAP):
            got.append(r)
    return got[:3]


def melody(notes, r):
    # how much a statement is the melody: its notes are the top line when they start, and the rest of the music
    # stays a minor 3rd or more under whatever motif note is sounding, so it isn't one more voice in the middle
    mine = {id(notes[i]) for i in r}
    ms = [notes[i] for i in r]
    a, b = ms[0][0], max(x[1] for x in ms)
    rest = [n for n in notes if id(n) not in mine and n[0] < b and n[1] > a]
    top = sum(not any(n[2] > x[2] and n[0] <= x[0] + 0.03 and n[1] > x[0] + 0.03 for n in rest) for x in ms) / len(ms)
    bad = 0
    for n in rest:
        on = [x[2] for x in ms if x[0] - 0.03 <= max(n[0], a) < x[1]]
        bad += bool(on) and n[2] > min(on) - 3
    return 0.5 * top + 0.5 * (1 - bad / max(len(rest), 1))


def clear_reward(ctx, new, m):
    t0 = ctx[-1][0]
    span = max(n[0] for n in new) - t0 if new else 0
    if len(new) < 5 or span < 2 * SEG:
        return {"few": True}
    notes = sorted(ctx + new)
    real = returns(notes, m, t0)
    # same rhythm and notes in another order, busy music finds that about as often as the real one by luck
    ps = [p for a, b, p in m]
    random.Random(str(m)).shuffle(ps)
    sham = returns(notes, [(a, b, p) for (a, b, _), p in zip(m, ps)], t0)

    # a return only counts all the way when it's the melody, squared so half of a melody is a quarter of the credit
    mr, ms = [melody(notes, r) for r in real], [melody(notes, r) for r in sham]
    fit = []
    for r in real:
        mine = {id(notes[i]) for i in r}
        for i in r:
            x = notes[i]
            fit += [(x[2] - n[2]) % 12 in (0, 3, 4, 5, 7, 8, 9) for n in notes if id(n) not in mine and n[0] <= x[0] + 0.05 and n[1] > x[0]]
    ratio = len(new) / max(span, 1.0) / (len(ctx) / max(t0 - ctx[0][0], 1.0))
    dense = 2 * min(max(ratio - DENSE, 0.0) + 4 * max(SPARSE - ratio, 0.0), 1.0) + 2 * min(max(len(new) / span - MOST, 0.0) / 2, 1.0)
    return {"few": False, "back": (sum(x * x for x in mr) - sum(x * x for x in ms)) / 3, "real": len(real), "sham": len(sham),
            "clear": sum(mr) / max(len(mr), 1), "fit": sum(fit) / max(len(fit), 1) if fit else 0.0, "dense": float(dense), "ratio": float(ratio)}


def clear_total(p, hw, cw, dw):
    if p["few"]:
        return -2.0
    return hw * p["back"] + cw * p["clear"] + dw * p["fit"] - p["dense"]


def long_total(p, hw, cw, dw, real):
    if p["few"]:
        return -2.0
    return hw * p["hit"] + cw * min(p["cons"], real["cons"]) / real["cons"] - dw * max(p["div"] - real["div"], 0.0) - p["again"] - p["dense"]


def make_long_tries(n, ckpt):
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    model = load_model(ckpt).to(torch.bfloat16).eval()
    metric = ContinuityMetric.from_checkpoint(device="cuda")

    cfg = {**CFG, "full_context": True, "motif_len": 14, "target_seconds": 6.0, "fresh": True}
    if CTX:
        cfg["context_seconds"] = CTX
    pieces = load_pieces(ROOT, os.path.join(ROOT, "maestro-v3.0.0.csv"), "train", os.path.join(DATA, "token-cache-train.pkl"))
    relength_motifs(pieces, 14, True, seconds=3)
    rng = random.Random(8)
    wins, tried, start = [], 0, time.time()

    while tried < n:
        piece = rng.choice(pieces)
        w = sample_window(piece, cfg, tok, rng, need_motifs=True)
        if w is None:
            continue
        tried += 1
        m = [tuple(x) for x in w["motif_cands"][0]]
        prefix = with_motifs(w, [m], tok)["prefix"]
        ctx = [list(x) for x in w["context_notes"]]
        if PLACED:
            v = sorted(x[3] for x in ctx)[len(ctx) // 2]
            at = ctx[-1][0] + 0.25 - m[0][0]
            ctx = sorted(ctx + [[a + at, b + at, p, v] for a, b, p, *_ in m])
        t0 = ctx[-1][0]
        notes = [list(ctx) for _ in range(TRIES)]
        chunks = [[] for _ in range(TRIES)]
        done = [False] * TRIES

        for _ in range(40):
            todo = [i for i in range(TRIES) if not done[i]]
            if not todo:
                break
            ctxs = [[x for x in notes[i] if x[0] > notes[i][-1][0] - cfg["context_seconds"]][-600:] for i in todo]
            ids = [notes_to_ids(c, tok) for c in ctxs]
            gens = sample(model, [torch.cat([prefix, torch.tensor(c)]) for c in ids], CHUNK)
            for i, c, cid, g in zip(todo, ctxs, ids, gens):
                if tok.eos_token_id in g:
                    g = g[:g.index(tok.eos_token_id) + 1]
                    done[i] = True
                new = new_notes(tok, cid, g, c[0][0])
                chunks[i].append({"context": torch.tensor(cid), "target": torch.tensor(g)})
                notes[i] = sorted(notes[i] + new)
                if not new or notes[i][-1][0] - t0 >= LONG:
                    done[i] = True

        if CLEAR:
            # notes and motif kept too, so the reward can change later without making the tries again
            tries = [(clear_reward(ctx, x[len(ctx):], m), c) for x, c in zip(notes, chunks)]
            wins.append({"prefix": prefix, "tries": tries, "real": None, "ctx": ctx, "notes": [x[len(ctx):] for x in notes], "motif": m})
        else:
            tries = [(long_reward(metric, ctx, x[len(ctx):], m), c) for x, c in zip(notes, chunks)]
            real = segs(metric, [list(x) for x in piece["raw"]], w["cut"])
            wins.append({"prefix": prefix, "tries": tries, "real": real})
        if tried % 25 == 0:
            ok = [p for w in wins[-25:] for p, _ in w["tries"] if not p["few"]]
            if CLEAR:
                avg = lambda k: sum(p[k] for p in ok) / max(len(ok), 1)
                print(f"{tried} windows, {len(ok)}/{25 * TRIES} tries long enough, returns {avg('real'):.2f}, sham {avg('sham'):.2f}, clear {avg('clear'):.2f}, "
                      f"fit {avg('fit'):.2f}, dense {avg('dense'):.2f}, {(time.time() - start) / tried:.1f}s/window", flush=True)
                torch.save(wins, SAVE)
                continue
            print(f"{tried} windows, {len(ok)}/{25 * TRIES} tries long enough, consistency {sum(p['cons'] for p in ok) / max(len(ok), 1):.3f}, "
                  f"diversity {sum(p['div'] for p in ok) / max(len(ok), 1):.3f}, hit {sum(p['hit'] for p in ok) / max(len(ok), 1):.2f}, {(time.time() - start) / tried:.1f}s/window", flush=True)
            torch.save(wins, SAVE)
    torch.save(wins, SAVE)
    print(f"saved {len(wins)} windows", flush=True)


def make_long_pairs(hw, cw, dw):
    wins = torch.load(SAVE, weights_only=False)
    reals = [w["real"] for w in wins if w["real"]]
    real = {k: sum(r[k] for r in reals) / len(reals) for k in ("cons", "div")}
    print(f"real music over {len(reals)} windows: consistency {real['cons']:.3f}, diversity {real['div']:.3f}", flush=True)
    pairs = []
    for w in wins:
        tries = sorted(w["tries"], key=lambda x: long_total(x[0], hw, cw, dw, real))
        if long_total(tries[-1][0], hw, cw, dw, real) - long_total(tries[0][0], hw, cw, dw, real) >= MIN_GAP:
            pairs.append({"prefix": w["prefix"], "chosen": tries[-1][1], "rejected": tries[0][1]})
    torch.save(pairs, "dpo_pairs.pt")
    print(f"hit x{hw:g}, consistency x{cw:g}, diversity x{dw:g}: saved {len(pairs)} pairs", flush=True)


def make_pairs(hw, fw):
    pairs = []
    for w in torch.load("dpo_tries.pt", weights_only=False):
        tries = sorted(w["tries"], key=lambda x: total(x[0], hw, fw))
        if total(tries[-1][0], hw, fw) - total(tries[0][0], hw, fw) >= MIN_GAP:
            pairs.append({"prefix": w["prefix"], "chosen": [{"context": w["context"], "target": torch.tensor(tries[-1][1])}],
                          "rejected": [{"context": w["context"], "target": torch.tensor(tries[0][1])}]})
    torch.save(pairs, "dpo_pairs.pt")
    print(f"hit x{hw:g}, fit x{fw:g}: saved {len(pairs)} pairs", flush=True)


def logps(model, batch):
    input_ids, mask, labels, _ = [t.cuda() for t in batch[:4]]
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(input_ids, attention_mask=mask)[0]
    lp = -F.cross_entropy(logits[:, :-1].float().transpose(1, 2), labels[:, 1:], ignore_index=IGNORE, reduction="none")
    return lp.sum(-1)


def try_logp(model, prefix, chunks, w=None):
    """summed log prob of a try over its chunks. with w it backprops w times that instead, a few chunks at a time"""
    res = 0.0
    for i in range(0, len(chunks), PER):
        batch = collate([{"prefix": prefix, **c} for c in chunks[i:i + PER]], 2048)
        if w is None:
            with torch.no_grad():
                res += logps(model, batch).sum().item()
        else:
            (w * logps(model, batch).sum()).backward()
    return res


def train(ckpt, out, lr=1e-6):
    pairs = torch.load("dpo_pairs.pt")
    rng = random.Random(0)
    rng.shuffle(pairs)
    held, pairs = pairs[:int(len(pairs) * HOLD)], pairs[int(len(pairs) * HOLD):]
    model = load_model(ckpt).train()
    ref = load_model(ckpt).to(torch.bfloat16).eval()
    for p in ref.parameters():
        p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=len(pairs))

    def margin(p):
        lp = {k: try_logp(model, p["prefix"], p[k]) - try_logp(ref, p["prefix"], p[k]) for k in ("chosen", "rejected")}
        return BETA * (lp["chosen"] - lp["rejected"])

    def check():
        right = [margin(p) > 0 for p in held]
        return sum(right) / max(len(right), 1)

    # one pass only, a second one just memorized the pairs
    print(f"{len(pairs)} train pairs, {len(held)} held out, held out chosen ahead {check():.2f} before", flush=True)
    losses, right, start = [], [], time.time()
    for i, p in enumerate(pairs):
        # a long try doesn't fit in one pass, so get the margin first, then push each chunk by the dpo loss's slope at that margin
        m = torch.tensor(margin(p))
        loss = -F.logsigmoid(m)
        w = BETA * torch.sigmoid(-m).item()
        optimizer.zero_grad()
        try_logp(model, p["prefix"], p["chosen"], -w)
        try_logp(model, p["prefix"], p["rejected"], w)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())
        right.append(m.item() > 0)
        if (i + 1) % 50 == 0:
            print(f"step {i + 1}: loss {sum(losses[-50:]) / 50:.4f}, chosen ahead {sum(right[-50:]) / 50:.2f}, {(time.time() - start) / (i + 1):.2f}s/step", flush=True)
        if (i + 1) % 200 == 0:
            print(f"held out chosen ahead {check():.2f}", flush=True)

    print(f"held out chosen ahead {check():.2f} after", flush=True)
    torch.save(model.state_dict(), out)
    print(f"saved {out}", flush=True)


def grpo(ckpt, out, hw, cw, dw, lr=1e-6):
    wins = torch.load(SAVE, weights_only=False)
    reals = [w["real"] for w in wins if w["real"]]
    real = {k: sum(r[k] for r in reals) / len(reals) for k in ("cons", "div")} if reals else None
    random.Random(0).shuffle(wins)
    model = load_model(ckpt).train()
    if CTX:
        # same as trainingtokens, 30 s chunks only fit with each layer checkpointed and no kv cache
        for layer in model.model.encode_layers:
            layer.forward = lambda *a, f=layer.forward, **k: torch.utils.checkpoint.checkpoint(f, *a, use_reentrant=False, **k)
        model.config.use_cache = False
    if CLEAR:
        ref = load_model(ckpt).to(torch.bfloat16).eval()
        for p in ref.parameters():
            p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=len(wins))

    # each try is scored against the other 3 from the same window, so all 4 get used, not just best and worst
    used, start = 0, time.time()
    for i, w in enumerate(wins):
        if CLEAR:
            # it only gets to farm the reward by moving away from what it started as if the reward is worth it
            # scored again from the saved notes, so a change to the reward doesn't need new tries
            r = [clear_total(clear_reward(w["ctx"], x, w["motif"]), hw, cw, dw) for x in w["notes"]]
            if len(set(r)) > 1:
                ns = [sum(len(ch["target"]) for ch in c) for _, c in w["tries"]]
                r = [x - KL * (try_logp(model, w["prefix"], c) - try_logp(ref, w["prefix"], c)) / n for x, (_, c), n in zip(r, w["tries"], ns)]
        else:
            r = [long_total(p, hw, cw, dw, real) for p, _ in w["tries"]]
        mean = sum(r) / len(r)
        std = (sum((x - mean) ** 2 for x in r) / len(r)) ** 0.5
        if std < 0.1:
            continue
        optimizer.zero_grad()
        for (_, c), x in zip(w["tries"], r):
            n = sum(len(ch["target"]) for ch in c)
            try_logp(model, w["prefix"], c, -(x - mean) / std / n)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        used += 1
        if used % 50 == 0:
            print(f"{i + 1} windows, {used} used, {(time.time() - start) / used:.2f}s/step", flush=True)

    print(f"used {used} of {len(wins)} windows", flush=True)
    torch.save(model.state_dict(), out)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "rescore":
        # what the current reward makes of the saved tries
        wins = torch.load(SAVE, weights_only=False)
        ps = [clear_reward(w["ctx"], x, w["motif"]) for w in wins for x in w["notes"]]
        ok = [p for p in ps if not p["few"]]
        got = [p for p in ok if p["real"]]
        print(f"{len(ok)} tries, {len(got)} with a return, melody {sum(p['clear'] for p in got) / max(len(got), 1):.2f} of those, "
              f"{sum(p['clear'] >= 0.8 for p in got)} at 0.8 or more, sham {sum(p['sham'] for p in ok)}, dense {sum(p['dense'] for p in ok) / len(ok):.2f}", flush=True)
        r = [[clear_total(clear_reward(w["ctx"], x, w["motif"]), 2, 0, 0.5) for x in w["notes"]] for w in wins]
        print(f"{sum(len(set(x)) > 1 for x in r)} of {len(wins)} windows where the tries score differently", flush=True)
    elif sys.argv[1] == "grpo":
        grpo(sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]))
    elif sys.argv[1] == "tries":
        make_tries(int(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "pairs":
        make_pairs(float(sys.argv[2]), float(sys.argv[3]))
    elif sys.argv[1] == "longtries":
        make_long_tries(int(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "longpairs":
        make_long_pairs(float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]))
    else:
        train(sys.argv[2], sys.argv[3])
