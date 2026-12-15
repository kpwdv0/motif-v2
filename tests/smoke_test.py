import random

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import motifsteer.generate as lt
import training.dpo
import training.grpo
from motifsteer.strict import find_runs
from motifsteer.tokens import MODEL, REV, CFG, IGNORE, beat_grid, collate, generate_mix, notes_to_ids, with_motifs

# python -m tests.smoke_test from the repo root (with src on the path or the package installed)
# a tiny random aria with the real tokenizer, so every piece runs on cpu in seconds without the 2.6 gb weights
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
cfg = AutoConfig.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
cfg.update({"hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 2, "num_hidden_layers": 2, "initializer_range": 0.02})
torch.manual_seed(0)
model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)

rng = random.Random(0)
notes = [[i * 0.25, i * 0.25 + 0.4, 60 + rng.choice([0, 2, 4, 5, 7, 9, 11, 12]), 70] for i in range(48)]
motif = [(0.0, 0.25, 64), (0.25, 0.5, 67), (0.5, 0.75, 72), (0.75, 1.0, 67)]

ids = notes_to_ids(notes, tok)
assert len(ids) > 48, len(ids)
print("tokenize ok,", len(ids), "tokens")

ex = with_motifs({"context": torch.tensor(ids[:-20]), "target": torch.tensor(ids[-20:])}, [motif], tok)
input_ids, mask, labels = collate([ex, ex], 512)[:3]
logits = model(input_ids, attention_mask=mask)[0]
loss = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), labels[:, 1:], ignore_index=IGNORE)
loss.backward()
assert torch.isfinite(loss)
print("train step ok, loss", round(loss.item(), 3))

model.eval()
grid = beat_grid(notes)
gens = generate_mix(model, tok, notes, [(motif, 4.0)], CFG, max_new_tokens=20, pitch_only=True, dry=1.0, steady=4.0, n=2,
                    lock=(grid[0], grid[1] + notes[0][0]) if grid else None, bass=2.0, want=0.2)
assert len(gens) == 2 and all(len(g) > 0 for g in gens)
new = lt.new_notes(tok, notes, gens[0])
print("generate ok,", len(gens[0]), "tokens,", len(new), "notes")

assert find_runs(notes + [[12 + s, 12 + e, p, 80] for s, e, p in motif], motif, True)
print("motif search ok")
print("smoke test passed")
