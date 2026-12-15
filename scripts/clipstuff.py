import json
import os
import sys

import matplotlib.pyplot as plt
import pretty_midi

from motifsteer.motifs import too_samey
from motifsteer.strict import b_section, find_runs, strict

# finds the best A B A clips and saves each one in its own folder: the clip, each motif on its own, and a piano roll with motif notes colored
# python clipstuff.py <listening-tokens json> [how many] [out folder] [keys]
# keys = for runs with fitkey, the motif counts in any key since it got moved on purpose

PATH = sys.argv[1]
HOW_MANY = int(sys.argv[2]) if len(sys.argv) > 2 else 2
OUT = sys.argv[3] if len(sys.argv) > 3 else "clips"
KEYS = "keys" in sys.argv[4:]
LEAD = 3.0  # seconds of real piano before the model takes over
BANDS = {"-": "white", "A": "#e6f0ff", "B": "#fff0e6", "AB": "#f2ecf8", "BA": "#f2ecf8"}


def save_midi(notes, path):
    midi = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)

    for s, e, p, v in notes:
        inst.notes.append(pretty_midi.Note(velocity=int(v), pitch=int(p), start=s, end=e))
    midi.instruments.append(inst)
    midi.write(path)


def section_scores(w):
    # how well B came out in the B part, and A in the A parts, for the hard cut version
    v = {x["name"]: x for x in w["versions"]}["A B A cut"]
    lo, hi = b_section(v)
    gen = v["gen_start"]
    inside = [n for n in v["notes"] if lo <= n[0] < hi]
    before = [n for n in v["notes"] if gen <= n[0] < lo]
    after = [n for n in v["notes"] if n[0] >= hi]
    return strict(inside, w["b"], KEYS), (strict(before, w["a"], KEYS) + strict(after, w["a"], KEYS)) / 2


def stuck(w):
    # fewest different pitches the model plays in any 10 s, really low means it got stuck on a note
    v = {x["name"]: x for x in w["versions"]}["A B A cut"]
    on = sorted((n[0], n[2]) for n in v["notes"] if n[0] >= v["gen_start"])
    low, t = 99, v["gen_start"]

    while t < on[-1][0] - 10:
        low = min(low, len({p for s, p in on if t <= s < t + 10}))
        t += 2
    return low < 4


def motif_file(m, path):
    t0 = m[0][0]
    save_midi([[s - t0, e - t0, p, 90] for s, e, p in m], path)


def draw(w, v, title, path):
    t0 = v["gen_start"] - LEAD
    notes = [[s - t0, e - t0, p, vel] for s, e, p, vel in v["notes"] if s >= t0]
    end = max(n[1] for n in notes)
    chunks = v["chunks"]

    # only look for motifs in what the model played
    model = [i for i, n in enumerate(notes) if n[0] >= LEAD]
    sub = [notes[i] for i in model]
    color = {}
    # same pitch or whole octaves up or down still counts, any key with keys
    for runs, c in ((find_runs(sub, w["a"], True, not KEYS), "#2f6fd6"), (find_runs(sub, w["b"], True, not KEYS), "#e0661f")):
        for run in runs:
            for i in run:
                color[model[i]] = c

    fig, ax = plt.subplots(figsize=(18, 6))

    # light bands for which motif the model was given
    for j, c in enumerate(chunks):
        stop = chunks[j + 1]["start"] - t0 if j + 1 < len(chunks) else end
        ax.axvspan(c["start"] - t0, stop, color=BANDS[c["label"]], zorder=0)
        if j == 0 or c["label"] != chunks[j - 1]["label"]:
            ax.text(c["start"] - t0 + 0.2, 0.97, f"{c['label']} on", transform=ax.get_xaxis_transform(), fontsize=10, va="top")

    for i, (s, e, p, vel) in enumerate(notes):
        c = color.get(i, "#c4c4c4" if s < LEAD else "#555555")
        ax.barh(p, e - s, left=s, height=0.85, color=c, zorder=2 if i in color else 1)

    ax.axvline(LEAD, color="red", lw=1)
    ax.set_xlim(0, end)
    ax.set_xlabel("seconds")
    ax.set_ylabel("pitch")
    ax.set_title(title)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#2f6fd6", "#e0661f", "#555555", "#c4c4c4")]
    ax.legend(handles, ["motif A notes", "motif B notes", "other notes", "real piano"], loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)

    return len([c for c in color.values() if c == "#2f6fd6"]), len([c for c in color.values() if c == "#e0661f"])


if __name__ == "__main__":
    data = json.load(open(PATH))

    # skip trills, the old check missed them on 14 note motifs
    samey = lambda m: too_samey([b[2] - a[2] for a, b in zip(m, m[1:])])
    scores = [(section_scores(w), i) for i, w in enumerate(data) if not stuck(w) and not samey(w["a"]) and not samey(w["b"])]
    scores.sort(key=lambda x: x[0][0] + x[0][1], reverse=True)

    for rank, ((b, a), i) in enumerate(scores[:HOW_MANY]):
        w = data[i]
        v = {x["name"]: x for x in w["versions"]}["A B A cut"]
        folder = os.path.join(OUT, f"clip{rank + 1}_piece{i}")
        os.makedirs(folder, exist_ok=True)

        t0 = v["gen_start"] - LEAD
        save_midi([[s - t0, e - t0, p, vel] for s, e, p, vel in v["notes"] if s >= t0], os.path.join(folder, "clip.mid"))
        motif_file(w["a"], os.path.join(folder, "motif_A.mid"))
        motif_file(w["b"], os.path.join(folder, "motif_B.mid"))

        title = f"piece {i}: A then B then A (red line = model takes over)"
        na, nb = draw(w, v, title, os.path.join(folder, "piano_roll.png"))

        # same piece with the blended handover, to compare
        vb = {x["name"]: x for x in w["versions"]}["A B A blend"]
        t0 = vb["gen_start"] - LEAD
        save_midi([[s - t0, e - t0, p, vel] for s, e, p, vel in vb["notes"] if s >= t0], os.path.join(folder, "clip_blend.mid"))
        draw(w, vb, f"piece {i}: A then B then A, blended handover (red line = model takes over)", os.path.join(folder, "piano_roll_blend.png"))

        print(f"clip {rank + 1}: piece {i}, B in B part {b:.2f}, A in A parts {a:.2f}, colored {na} A notes and {nb} B notes")
