import os
import sys

import matplotlib.pyplot as plt
import pretty_midi
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from motifsteer.motifs import loadnotes
from motifsteer.tokens import notes_to_ids
from motifsteer import paths

# plain aria, no motifs: real piano seed, one long generate, saves a midi and a piano roll
# python rollstuff.py <midi> [checkpoint]

PATH = sys.argv[1]
CKPT = sys.argv[2] if len(sys.argv) > 2 else None
START = 30.0  # seconds into the piece
SEED_SECONDS = 20.0
NEW_TOKENS = 1024
OUT = "listening"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained("loubb/aria-medium-base", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained("loubb/aria-medium-base", trust_remote_code=True)
    if CKPT:
        model.load_state_dict(torch.load(paths.ckpt(CKPT)))
    model = model.to("cuda").eval()

    seed = [n for n in loadnotes(PATH) if START <= n[0] < START + SEED_SECONDS]
    ids = torch.tensor([notes_to_ids(seed, tok)]).cuda()

    out = model.generate(ids, max_new_tokens=NEW_TOKENS, do_sample=True, temperature=0.95, top_p=0.95)
    out = [t for t in out[0].tolist() if t != tok.eos_token_id]

    name = os.path.basename(CKPT).replace(".pt", "") if CKPT else "base"
    name += "_" + os.path.basename(PATH).split("--")[-1].replace(".midi", "")[:20]
    mid_path = os.path.join(OUT, f"roll_{name}.mid")
    tok.decode(out).to_midi().save(mid_path)

    # piano roll, seed in grey, aria in blue
    seed_end = seed[-1][0] - seed[0][0] + 0.01  # last seed note start, aria's notes come after
    notes = [n for inst in pretty_midi.PrettyMIDI(mid_path).instruments for n in inst.notes]

    plt.figure(figsize=(16, 5))
    for n in notes:
        color = "grey" if n.start < seed_end else "tab:blue"
        plt.barh(n.pitch, n.end - n.start, left=n.start, height=0.8, color=color)

    plt.axvline(seed_end, color="red")
    plt.xlabel("seconds")
    plt.ylabel("pitch")
    plt.title(name)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"roll_{name}.png"), dpi=100)

    print(f"saved roll_{name}, {len(notes)} notes, seed ends at {seed_end:.1f}s")
