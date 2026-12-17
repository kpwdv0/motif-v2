import os
import random
import sys
import tempfile
import time
from collections import Counter

import pretty_midi
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from eval.score_continuity import to_midi
from motifsteer.strict import find_runs
from motifsteer.tokens import MODEL, REV, CFG, IGNORE, PAD_ID, load_pieces, relength_motifs, sample_window, with_motifs, collate, notes_to_ids, pick
from yinyang.metrics.inference import score_midi, crop_midi, tokenize_midi, scores_from_embeddings
from yinyang.metrics.tokenization.midi import MidiDict
from yinyang.metrics.scoring import ContinuityMetric
from motifsteer import paths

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
BACK = 3  # comebacks in 30 s that still count, about every 8 s
# ctx30 = tries and training with 30 s of context, for checkpoint_mixed30
CTX = next((float(a[3:]) for a in sys.argv if a.startswith("ctx")), 0)
PER = 2 if CTX else 6
DATA = paths.DATA
ROOT = os.path.join(DATA, "maestro-v3.0.0")


def load_model(ckpt):
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    model.load_state_dict(torch.load(paths.ckpt(ckpt)))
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


def no_bass(notes, a, b):
    # share of the 5 s stretches between a and b with no note below g3
    spans = [a + 5 * i for i in range(max(int((b - a) // 5), 1))]
    return sum(not any(s <= n[0] < s + 5 and n[2] < 55 for n in notes) for s in spans) / len(spans)


def clarity(notes):
    # same autocorrelation peak beat_grid uses
    if len(notes) < 8:
        return 0.0
    on = sorted(set(round(n[0] - notes[0][0], 2) for n in notes))
    if len(on) < 8:
        return 0.0
    x = torch.zeros(int(on[-1] * 100) + 1)
    x[[int(t * 100) for t in on]] = 1
    x = F.conv1d(x.view(1, 1, -1), torch.ones(1, 1, 5) / 5, padding=2).view(-1)
    x = x - x.mean()
    ac = F.conv1d(x.view(1, 1, -1), x.view(1, 1, -1), padding=len(x) - 1).view(-1)[len(x) - 1:]
    if len(ac) < 120 or ac[0] <= 0:
        return 0.0
    return float((ac / ac[0])[25:120].max())


def long_reward(metric, ctx, new, m):
    t0 = ctx[-1][0]
    if len(new) < 5 or max(n[0] for n in new) - t0 < 2 * SEG:
        return {"few": True}
    notes = ctx + new
    starts = sorted(min(notes[i][0] for i in r) for r in find_runs(notes, m, True))
    starts = [s for s in starts if s > t0]

    hit = max(0.0, 1 - (starts[0] - t0) / 6) if starts else 0.0
    again = sum(0.5 < b - a < REST for a, b in zip(starts, starts[1:]))
    # times it comes back at least REST after the last time, hit only counts the first one
    back, prev = 0, starts[0] if starts else 0
    for s in starts[1:]:
        if s - prev >= REST:
            back, prev = back + 1, s
    ratio = len(new) / max(max(n[0] for n in new) - t0, 1.0) / (len(ctx) / max(t0 - ctx[0][0], 1.0))
    # too sparse is punished too, grpo run 1 got its consistency up by playing half as many notes
    dense = 2 * min(max(ratio - DENSE, 0.0) + 4 * max(SPARSE - ratio, 0.0), 1.0)
    # left hand and beat next to what the context had, only losing them counts
    bass = max(no_bass(new, t0, t0 + LONG) - no_bass(ctx, ctx[0][0], t0), 0.0)
    beat = max(clarity([n for n in ctx if n[0] > t0 - SEG]) - sum(clarity([n for n in new if t0 + a <= n[0] < t0 + a + SEG]) for a in (0, SEG, 2 * SEG)) / 3, 0.0)
    s = segs(metric, new, t0)
    if s is None:
        return {"few": True}
    return {"few": False, "hit": float(hit), "again": int(again), "dense": float(dense), "ratio": float(ratio), "back": back, "bass": float(bass), "beat": float(beat), **s}


def long_total(p, hw, cw, dw, real, rw=0, bw=0, tw=0, aw=0):
    if p["few"]:
        return -2.0
    r = hw * p["hit"] + cw * min(p["cons"], real["cons"]) / real["cons"] - dw * max(p["div"] - real["div"], 0.0) - p["again"] - p["dense"]
    # all 0 = the grpo30s reward
    if rw or bw or tw or aw:
        r += rw * min(p["back"], BACK) / BACK - bw * p["bass"] - tw * p["beat"] + aw * (p["aria"] - real["aria"])
    return r


def make_long_tries(n, ckpt, out="dpo_longtries.pt", seed=8):
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    model = load_model(ckpt).to(torch.bfloat16).eval()
    # plain aria scores each try without the prefix, it's never seen one
    base =AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True).to("cuda", torch.bfloat16).eval()
    metric = ContinuityMetric.from_checkpoint(device="cuda")

    cfg = {**CFG, "full_context": True, "motif_len": 14, "target_seconds": 6.0, "fresh": True}
    if CTX:
        cfg["context_seconds"] = CTX
    pieces = load_pieces(ROOT, os.path.join(ROOT, "maestro-v3.0.0.csv"), "train", os.path.join(DATA, "token-cache-train.pkl"))
    relength_motifs(pieces, 14, True, seconds=3)
    rng = random.Random(seed)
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

        tries = [(long_reward(metric, ctx, x[len(ctx):], m), c) for x, c in zip(notes, chunks)]
        for p, c in tries:
            if not p["few"]:
                p["aria"] = try_logp(base, torch.zeros(0, dtype=torch.long), c) / sum(len(ch["target"]) for ch in c)
        real = segs(metric, [list(x) for x in piece["raw"]], w["cut"])
        wins.append({"prefix": prefix, "tries": tries, "real": real})
        if tried % 25 == 0:
            ok = [p for w in wins[-25:] for p, _ in w["tries"] if not p["few"]]
            print(f"{tried} windows, {len(ok)}/{25 * TRIES} tries long enough, consistency {sum(p['cons'] for p in ok) / max(len(ok), 1):.3f}, "
                  f"diversity {sum(p['div'] for p in ok) / max(len(ok), 1):.3f}, hit {sum(p['hit'] for p in ok) / max(len(ok), 1):.2f}, "
                  + ", ".join(f"{k} {sum(p[k] for p in ok) / max(len(ok), 1):.2f}" for k in ("back", "bass", "beat", "aria"))
                  + f", {(time.time() - start) / tried:.1f}s/window", flush=True)
            torch.save(wins, out)
    torch.save(wins, out)
    print(f"saved {len(wins)} windows", flush=True)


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


if __name__ == "__main__":
    # python -m training.make_tries longtries <n windows> <checkpoint> <out.pt> [ctx30] [seed9]
    # python -m training.make_tries tries <n windows> <checkpoint>
    # seed picks the windows, 8 made grpo_tries_run3, round 2 uses 9 so it gets new ones
    if sys.argv[1] == "longtries":
        make_long_tries(int(sys.argv[2]), sys.argv[3], sys.argv[4], next((int(a[4:]) for a in sys.argv if a.startswith("seed")), 8))
    else:
        make_tries(int(sys.argv[2]), sys.argv[3])
