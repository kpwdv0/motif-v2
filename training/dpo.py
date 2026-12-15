import random
import sys
import time

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

from training.make_tries import BETA, HOLD, MIN_GAP, load_model, long_total, total, try_logp


def make_long_pairs(hw, cw, dw):
    wins = torch.load("dpo_longtries.pt", weights_only=False)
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


if __name__ == "__main__":
    # python -m training.dpo pairs <hit weight> <fit weight>
    # python -m training.dpo longpairs <hit weight> <consistency weight> <diversity weight>
    # python -m training.dpo train <checkpoint> <out.pt>
    if sys.argv[1] == "pairs":
        make_pairs(float(sys.argv[2]), float(sys.argv[3]))
    elif sys.argv[1] == "longpairs":
        make_long_pairs(float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]))
    else:
        train(sys.argv[2], sys.argv[3])
