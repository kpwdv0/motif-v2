import random
import sys
import time

import torch
import torch.utils.checkpoint
from torch.optim.lr_scheduler import CosineAnnealingLR

from training.make_tries import CTX, load_model, long_total, try_logp


def grpo(ckpt, out, tries, hw, cw, dw, rw=0, bw=0, tw=0, aw=0, lr=1e-6):
    wins = torch.load(tries, weights_only=False)
    reals = [w["real"] for w in wins if w["real"]]
    real = {k: sum(r[k] for r in reals) / len(reals) for k in ("cons", "div")}
    if rw or bw or tw or aw:
        # no real music number for aria, so it's next to the average try
        ok =[p for w in wins for p, _ in w["tries"] if not p["few"]]
        real["aria"] = sum(p["aria"] for p in ok) / len(ok)
        for k in ("hit", "back", "bass", "beat", "aria", "cons", "div"):
            xs = [p[k] for p in ok]
            m = sum(xs) / len(xs)
            print(f"{k}: mean {m:.3f}, spread {(sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5:.3f}", flush=True)
    random.Random(0).shuffle(wins)
    model = load_model(ckpt).train()
    if CTX:
        # same as trainingtokens, 30 s chunks only fit with each layer checkpointed and no kv cache
        for layer in model.model.encode_layers:
            layer.forward = lambda *a, f=layer.forward, **k: torch.utils.checkpoint.checkpoint(f, *a, use_reentrant=False, **k)
        model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=len(wins))

    # each try is scored against the other 3 from the same window, so all 4 get used, not just best and worst
    used, start = 0, time.time()
    for i, w in enumerate(wins):
        r = [long_total(p, hw, cw, dw, real, rw, bw, tw, aw) for p, _ in w["tries"]]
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
    # python -m training.grpo <checkpoint> <out.pt> <tries.pt> <hit> <consistency> <diversity> [<comebacks> <bass> <beat> <aria>] [ctx30]
    grpo(sys.argv[1], sys.argv[2], sys.argv[3], *[float(a) for a in sys.argv[4:] if not a.startswith("ctx")])
