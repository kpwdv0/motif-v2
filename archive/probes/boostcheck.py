import os
import random

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from motifsteer.tokens import MODEL, REV, CFG, load_pieces, relength_motifs, sample_window, with_motifs, boosted

# boost 1e-6 should match a plain forward (same mask, just float), bigger boosts should move the odds more and more
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
model.load_state_dict(torch.load("checkpoint_mixedlen.pt"))
model = model.to("cuda", torch.bfloat16).eval()

data = os.path.expanduser("~/data")
root = os.path.join(data, "maestro-v3.0.0")
pieces = load_pieces(root, os.path.join(root, "maestro-v3.0.0.csv"), "validation", os.path.join(data, "token-cache-validation.pkl"))
cfg = {**CFG, "full_context": True, "motif_len": 14, "target_seconds": 6.0}
relength_motifs(pieces, 14, True, min_seconds=2.0, seconds=3)
rng = random.Random(5)
w = None
while w is None:
    w = sample_window(rng.choice(pieces), cfg, tok, rng, need_motifs=True)

pre = with_motifs(w, [w["motif_cands"][0]], tok)["prefix"]
x = torch.cat([pre, w["context"]]).unsqueeze(0).cuda()
with torch.no_grad():
    plain = F.log_softmax(boosted(model, x, DynamicCache(), len(pre), 0).logits[0, -1].float(), -1)
    for b in [1e-6, 1, 2, 4]:
        out = F.log_softmax(boosted(model, x, DynamicCache(), len(pre), b).logits[0, -1].float(), -1)
        print(f"boost {b:g}: kl from plain {F.kl_div(out, plain, log_target=True, reduction='sum').item():.4f}")
