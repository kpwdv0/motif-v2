import random
import torch
from transformers import AutoTokenizer
from training.make_tries import load_model, new_notes, ROOT, DATA
from motifsteer.tokens import MODEL, REV, CFG, load_pieces, relength_motifs, sample_window, with_motifs
import os

# notes per second and seconds covered in 180 new tokens, old model vs dpo, same windows and seeds
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
cfg = {**CFG, "full_context": True, "motif_len": 14, "target_seconds": 6.0, "fresh": True}
pieces = load_pieces(ROOT, os.path.join(ROOT, "maestro-v3.0.0.csv"), "validation", os.path.join(DATA, "token-cache-validation.pkl"))
relength_motifs(pieces, 14, True, seconds=3)
rng = random.Random(3)
ws = []
while len(ws) < 12:
    w = sample_window(rng.choice(pieces), cfg, tok, rng, need_motifs=True)
    if w:
        ws.append(w)
for ck in ["checkpoint_mixedlen.pt", "checkpoint_dpo.pt"]:
    model = load_model(ck).to(torch.bfloat16).eval()
    secs, rates, ctx_rates = [], [], []
    for i, w in enumerate(ws):
        torch.manual_seed(i)
        ex = with_motifs(w, [w["motif_cands"][0]], tok)
        p = torch.cat([ex["prefix"], ex["context"]]).unsqueeze(0).cuda()
        with torch.no_grad():
            g = model.generate(p, max_new_tokens=180, do_sample=True, temperature=0.9)[0, p.shape[1]:].tolist()
        ctx = [list(x) for x in w["context_notes"]]
        new = new_notes(tok, ex["context"].tolist(), g, ctx[0][0])
        span = max(n[0] for n in new) - ctx[-1][0] if new else 0
        secs.append(span)
        rates.append(len(new) / max(span, 0.1))
        ctx_rates.append(len(ctx) / 10)
    print(ck, "seconds per 180 tokens", round(sum(secs) / 12, 2), "notes/s", round(sum(rates) / 12, 1), "context notes/s", round(sum(ctx_rates) / 12, 1), flush=True)
    del model
    torch.cuda.empty_cache()
