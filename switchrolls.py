import json
import os
import sys

import matplotlib.pyplot as plt
import pretty_midi

# piano rolls + midi for the switching runs, one png per piece with every version stacked
# python switchrolls.py <listening-tokens json> [pieces]

PATH = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 4
OUT = "rolls"
COLORS = {"-": "white", "A": "#cfe3ff", "B": "#ffd9c2", "AB": "#e8dcf5", "BA": "#e8dcf5"}


def save_midi(notes, path):
    midi = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)

    for s, e, p, v in notes:
        inst.notes.append(pretty_midi.Note(velocity=int(v), pitch=int(p), start=s, end=e))
    midi.instruments.append(inst)
    midi.write(path)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    name = os.path.basename(PATH).replace(".json", "")

    for i, w in enumerate(json.load(open(PATH))[:N]):
        fig, axes = plt.subplots(len(w["versions"]), 1, figsize=(16, 3 * len(w["versions"])), sharex=True)

        for ax, v in zip(axes, w["versions"]):
            t0 = v["gen_start"] - 3
            notes = [n for n in v["notes"] if n[1] > t0]
            chunks = v["chunks"]

            # shade each chunk by which motif was on
            for j, c in enumerate(chunks):
                stop = chunks[j + 1]["start"] if j + 1 < len(chunks) else max(n[1] for n in notes)
                ax.axvspan(c["start"] - t0, stop - t0, color=COLORS[c["label"]])
                ax.text(c["start"] - t0 + 0.1, 1.0, c["label"], transform=ax.get_xaxis_transform(), va="bottom", fontsize=8)

            for s, e, p, vel in notes:
                ax.barh(p, e - s, left=s - t0, height=0.8, color="grey" if s < v["gen_start"] else "black")

            ax.axvline(3, color="red")
            ax.set_ylabel(v["name"])

            save_midi([[s - t0, e - t0, p, vel] for s, e, p, vel in notes if s >= t0],
                      os.path.join(OUT, f"{name}_{i}_{v['name'].replace(' ', '_')}.mid"))

        axes[-1].set_xlabel("seconds (red line = model takes over)")
        fig.suptitle(f"{name}, piece {i}: A {[n[2] for n in w['a']]}  B {[n[2] for n in w['b']]}")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, f"{name}_{i}.png"), dpi=80)
        plt.close(fig)

        print(f"saved piece {i}")
