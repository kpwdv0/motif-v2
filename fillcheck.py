import os, random, sys
from transformers import AutoTokenizer
from tokenstuff import CFG, MODEL, REV, load_pieces, relength_motifs, sample_window, make_train_example
from trainingtokens import ROOT, CSV, DATA

tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
pieces = load_pieces(ROOT, CSV, "validation", os.path.join(DATA, "token-cache-validation.pkl"))
cfg = {**CFG, "full_context": True, "cues": True, "lead": 2.0, "motif_len": 14, "target_seconds": 6.0, "fresh": True, "transpose_prob": 0.5,
       "motif_weight": 3.0, "handover": False, "variations": False, "motif_cut_prob": 0.9, "motif_drop_max": 0.5, "attn": 0.0}
relength_motifs(pieces, 14, True, seconds=3.0)

def ratio(w, m):
    notes = w["context_notes"] + w["target_notes"]
    a, b = min(s for s, e, q in m), max(s for s, e, q in m) + 0.3
    mine = {(round(s, 3), q) for s, e, q in m}
    other = [n for n in notes if (round(n[0], 3), n[2]) not in mine]
    before = sum(a - 4 <= n[0] < a for n in other) / 4
    return None if not before else sum(a <= n[0] < b for n in other) / (b - a) / before

rng = random.Random(0)
rs = []
while len(rs) < 400:
    w = sample_window(rng.choice(pieces), cfg, tok, rng)
    if w:
        rs += [ratio(w, m) for m in w["motif_played"] if m]
ok = [r for r in rs if r is not None]
print(len(rs), "returns, median accompaniment", sorted(ok)[len(ok) // 2], "kept by fill0.5:", sum(r is None or r >= 0.5 for r in rs) / len(rs))
for under, fill in [(1.0, 0.0), (3.0, 0.0), (3.0, 0.5)]:
    c = {**cfg, "under": under, "fill": fill}
    rng = random.Random(1)
    heavy = n = 0
    while n < 200:
        ex = make_train_example(rng.choice(pieces), c, tok, rng)
        if ex is None or ex["weights"] is None or not hasattr(ex["weights"], "__len__"):
            continue
        heavy += sum(float(x) >= 2.9 for x in ex["weights"]); n += 1
    print(f"under{under:g} fill{fill:g}: {heavy / n:.1f} tokens at weight 3 per example")
