import time

import torch
from transformers import AutoTokenizer, DynamicCache

import training.make_tries as d
from motifsteer.tokens import MODEL, REV, PAD_ID

model = d.load_model("checkpoint_mixedlen.pt").to(torch.bfloat16).eval()
torch.manual_seed(0)
a = torch.randint(10, 500, (300,))
b = torch.randint(10, 500, (120,))
x = torch.full((2, 300), PAD_ID)
mask = torch.zeros((2, 300), dtype=torch.long)
x[0], mask[0] = a, 1
x[1, 180:], mask[1, 180:] = b, 1
with torch.no_grad():
    both = model(x.cuda(), attention_mask=mask.cuda(), past_key_values=DynamicCache(), use_cache=True)[0][:, -1].float()
    alone = model(b.unsqueeze(0).cuda())[0][:, -1].float()
print("nan in batch:", torch.isnan(both).any().item(), "| padded row vs alone, biggest logit gap:", (both[1] - alone[0]).abs().max().item(), "of", alone.abs().max().item(), flush=True)
print("same top 5:", both[1].topk(5).indices.tolist() == alone[0].topk(5).indices.tolist(), flush=True)
del model
torch.cuda.empty_cache()

start = time.time()
d.make_long_tries(3, "checkpoint_mixedlen.pt")
print(f"{(time.time() - start) / 3:.1f}s per window", flush=True)
w = torch.load("dpo_longtries.pt", weights_only=False)
for x in w:
    print("real", x["real"], "| tries", [{k: round(v, 3) if isinstance(v, float) else v for k, v in p.items()} for p, _ in x["tries"]], "| chunks", [len(c) for _, c in x["tries"]], flush=True)
d.make_long_pairs(2, 2, 2)
torch.cuda.reset_peak_memory_stats()
start = time.time()
d.train("checkpoint_mixedlen.pt", "dpo_test.pt")
print(f"train took {time.time() - start:.0f}s for {len(torch.load('dpo_pairs.pt'))} pairs incl loading, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
