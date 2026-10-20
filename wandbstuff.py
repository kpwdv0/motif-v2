import collections
import glob
import json
import os
import sys

import numpy as np
import wandb

from strictstuff import strict, find_runs, b_section

# puts the scores for every listening run on wandb so they're all in one place
# python wandbstuff.py [project]

PROJECT = sys.argv[1] if len(sys.argv) > 1 else "motif-v2"


def scale(notes):
    # the 7 pitch classes that sound the longest
    c = collections.Counter()
    for s, e, p, v in notes:
        c[p % 12] += min(e - s, 1.0)
    return {pc for pc, _ in c.most_common(7)}


def steady(on):
    # for each 4 s window, how many onsets land on the best steady beat
    on = np.array(sorted(set(np.round(on, 3))))
    scores = []
    t = on[0] if len(on) else 0

    while len(on) and t + 4 <= on[-1]:
        o = on[(on >= t) & (on < t + 4)]
        if len(o) >= 6:
            best = 0
            for per in np.arange(0.25, 1.2, 0.01):
                sub = per / 2
                for ph in np.arange(0, sub, 0.02):
                    r = (o - t - ph) % sub
                    best = max(best, np.mean(np.minimum(r, sub - r) < 0.04))
            scores.append(best)
        t += 2

    return float(np.mean(scores)) if scores else 0.0


def quality(v):
    ns = [n for n in v["notes"] if v["gen_start"] <= n[0] < v["gen_start"] + 45]
    on = sorted(n[0] for n in ns)
    gaps = np.diff(on) if len(on) > 1 else np.array([0])

    stuck, run = 0, 1
    ps = [n[2] for n in sorted(ns)]
    for a, b in zip(ps, ps[1:]):
        run = run + 1 if a == b else 1
        stuck += run == 4

    return {"silences": int(np.sum(gaps > 1.5)), "stuck": stuck, "steady": steady(on)}


def score(path):
    data = json.load(open(path))
    names = [v["name"] for v in data[0]["versions"]]
    if "A B A cut" not in names:
        return None

    bex, bany, fits, per_min = [], [], [], []
    qual = {n: [] for n in names}

    for w in data:
        vs = {v["name"]: v for v in w["versions"]}
        span = b_section(vs["A B A cut"])
        if span is None:
            continue

        # did B come out while B was on
        cut = vs["A B A cut"]
        inside = [n for n in cut["notes"] if span[0] <= n[0] < span[1]]
        bex.append(strict(inside, w["b"]))
        bany.append(strict(inside, w["b"], True))

        # does B sit in the key of the 6 s before it
        gen = [n for n in cut["notes"] if n[0] >= cut["gen_start"]]
        sub = [n for n in gen if span[0] <= n[0] < span[1]]
        for r in find_runs(sub, w["b"], True):
            t0 = sub[r[0]][0]
            around = [n for n in gen if t0 - 6 <= n[0] < t0]
            if len(around) >= 10:
                k = sub[r[0]][2] - w["b"][0][2]
                sc = scale(around)
                fits.append(sum((m[2] + k) % 12 in sc for m in w["b"]) / len(w["b"]))

        # how often A gets played when it's on the whole time (for spamming), the 30 s runs don't have this one
        if "A A A" in vs:
            a = vs["A A A"]
            ga = [n for n in a["notes"] if n[0] >= a["gen_start"]]
            mins = (max(n[0] for n in ga) - a["gen_start"]) / 60
            per_min.append(len(find_runs(ga, w["a"], True)) / mins)

        for n in names:
            qual[n].append(quality(vs[n]))

    res = {"pieces": len(bex),
           "b_exact": np.mean(bex), "b_any_key": np.mean(bany),
           "b_whole_exact": sum(x == 1.0 for x in bex), "b_whole_any_key": sum(x == 1.0 for x in bany),
           "b_key_fit": np.mean(fits) if fits else 0.0,
           "a_per_min_median": np.median(per_min) if per_min else 0.0, "a_per_min_max": max(per_min, default=0.0)}

    for n in names:
        for k in ["silences", "stuck", "steady"]:
            res[f"{n}/{k}"] = np.mean([q[k] for q in qual[n]])

    return {k: float(v) for k, v in res.items()}


if __name__ == "__main__":
    # training curves from the fresh run
    hist = json.load(open("results/history_fresh.json"))
    wandb.init(project=PROJECT, name="train fresh", job_type="train")
    for h in hist:
        wandb.log({k: v for k, v in h.items() if k != "n"}, step=h["epoch"])
    wandb.finish()

    # loss with the right motif vs none / wrong / shifted for each checkpoint
    ev = json.load(open("results/eval_tokens.json"))
    wandb.init(project=PROJECT, name="eval tokens", job_type="eval")
    rows = [[ck, kind] + [d[k] for k in ["n", "motifs", "none", "wrong", "shifted", "gap_none", "gap_wrong"]]
            for ck, kinds in ev.items() for kind, d in kinds.items()]
    wandb.log({"eval_tokens": wandb.Table(columns=["checkpoint", "windows", "n", "motifs", "none", "wrong", "shifted", "gap_none", "gap_wrong"], data=rows)})
    wandb.finish()

    # one wandb run per listening run, plus a table with all of them
    table = []
    for path in sorted(glob.glob("listening-tokens/*.json")):
        name = os.path.basename(path)[:-5]
        res = score(path)
        if res is None:
            continue
        print(name, f"b any key {res['b_any_key']:.2f}, a per min {res['a_per_min_median']:.1f}")

        words = name.split("_")
        wandb.init(project=PROJECT, name=name, job_type="listen",
                   config={"checkpoint": name.split("_g")[0], "options": words})
        wandb.summary.update(res)
        wandb.finish()
        table.append((name, res))

    wandb.init(project=PROJECT, name="all listening runs", job_type="summary")
    # the 30 s runs are missing some columns so those stay empty
    keys = sorted({k for _, res in table for k in res})
    rows = [[name] + [res.get(k) for k in keys] for name, res in table]
    wandb.log({"listening_runs": wandb.Table(columns=["run"] + keys, data=rows)})
    wandb.finish()
