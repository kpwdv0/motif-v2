import json
import os
import sys

import matplotlib.pyplot as plt
import pretty_midi

# a little listening pack for one piece: both motifs, every version as midi + piano roll, and one quick file with the highlights
# python packstuff.py <listening-tokens json> <piece> [out folder] [only this version, like "A B A blend"]

PATH = sys.argv[1]
PIECE = int(sys.argv[2])
OUT = sys.argv[3] if len(sys.argv) > 3 else "pack"
ONLY = sys.argv[4] if len(sys.argv) > 4 else None
COLORS = {"-": "white", "A": "#cfe3ff", "B": "#ffd9c2", "AB": "#e8dcf5", "BA": "#e8dcf5"}
GAP = 2.0  # seconds of quiet between parts of the quick file


def write_midi(notes, path):
    midi = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)

    for s, e, p, v in notes:
        inst.notes.append(pretty_midi.Note(velocity=int(v), pitch=int(p), start=s, end=e))
    midi.instruments.append(inst)
    midi.write(path)


def motif_notes(m, times=2):
    # motifs are short so play them twice
    t0 = m[0][0]
    span = m[-1][1] - t0 + 0.6
    return [[s - t0 + r * span, e - t0 + r * span, p, 90] for r in range(times) for s, e, p in m]


def draw_version(ax, notes, chunks, gen, end):
    for j, c in enumerate(chunks):
        stop = chunks[j + 1]["start"] if j + 1 < len(chunks) else end
        ax.axvspan(c["start"], stop, color=COLORS[c["label"]])
        if j == 0 or c["label"] != chunks[j - 1]["label"]:
            ax.text(c["start"] + 0.1, 1.0, c["label"], transform=ax.get_xaxis_transform(), va="bottom", fontsize=9)

    for s, e, p, v in notes:
        ax.barh(p, e - s, left=s, height=0.8, color="grey" if s < gen else "black")
    ax.axvline(gen, color="red")


def draw_motif(ax, m, color):
    for s, e, p, v in m:
        ax.barh(p, e - s, left=s, height=0.8, color=color)
    ax.set_xlim(0, max(n[1] for n in m) + 0.3)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    w = json.load(open(PATH))[PIECE]

    # motifs
    a = motif_notes(w["a"])
    b = motif_notes(w["b"])
    write_midi(a, os.path.join(OUT, "01_motif_A.mid"))
    write_midi(b, os.path.join(OUT, "02_motif_B.mid"))

    # every version, times start at 0 where the real piano starts
    versions = []
    for i, v in enumerate(w["versions"]):
        if ONLY and v["name"] != ONLY:
            continue

        t0 = min(n[0] for n in v["notes"])
        notes = [[s - t0, e - t0, p, vel] for s, e, p, vel in v["notes"]]
        chunks = [dict(c, start=c["start"] - t0) for c in v["chunks"]]
        gen = v["gen_start"] - t0
        end = max(n[1] for n in notes)
        name = f"{i + 3:02d}_{v['name'].replace(' ', '_')}"

        write_midi(notes, os.path.join(OUT, name + ".mid"))
        versions.append((v["name"], notes, chunks, gen, end))

        switches = [f"{c['label']} at {c['start']:.1f}s" for j, c in enumerate(chunks) if j == 0 or c["label"] != chunks[j - 1]["label"]]
        print(f"{name}: real piano until {gen:.1f}s, ends {end:.1f}s, {', '.join(switches)}")

    # one picture with everything
    fig, axes = plt.subplots(len(versions) + 1, 1, figsize=(16, 3 * len(versions) + 2.5))

    # b goes right after a
    gap = a[len(w["a"]) - 1][1] + 0.5
    draw_motif(axes[0], [[s, e, p, v] for s, e, p, v in a[:len(w["a"])]], "#3b7dd8")
    draw_motif(axes[0], [[s + gap, e + gap, p, v] for s, e, p, v in b[:len(w["b"])]], "#e0702a")
    axes[0].set_xlim(0, gap + b[len(w["b"]) - 1][1] + 0.3)
    axes[0].set_title("motif A (blue) and motif B (orange)")

    end = max(x[4] for x in versions)
    for ax, (name, notes, chunks, gen, _) in zip(axes[1:], versions):
        draw_version(ax, notes, chunks, gen, end)
        ax.set_xlim(0, end)
        ax.set_ylabel(name)

    axes[-1].set_xlabel("seconds (grey = real piano, black = model, red line = model takes over)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "piano_roll.png"), dpi=90)
    plt.close(fig)

    if ONLY:
        sys.exit()

    # quick file: A, B, then the A B A cut version
    cut = next(x for x in versions if x[0] == "A B A cut")
    quick = a + [[s + a[-1][1] + GAP, e + a[-1][1] + GAP, p, v] for s, e, p, v in b]
    shift = quick[-1][1] + GAP
    quick += [[s + shift, e + shift, p, v] for s, e, p, v in cut[1]]
    write_midi(quick, os.path.join(OUT, "00_quick_listen.mid"))

    print(f"quick file: A at 0s, B at {a[-1][1] + GAP:.1f}s, A B A cut at {shift:.1f}s, model takes over at {shift + cut[3]:.1f}s")
