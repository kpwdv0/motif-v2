import json
import os
import random
import sys
import tempfile
from collections import Counter

import pretty_midi
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from doingstuff import skyline_melody
from tokenstuff import CFG, load_pieces, sample_window, generate_guided, notes_to_ids, foreign_motifs

# same as listeningstuff but for the motif token model: motifs go in front of the prompt,
# generate a couple seconds at a time, so switching = changing the prefix for the next chunk.
# "blend" here means the chunks around a switch get both motifs in the prefix

# python listeningtokens.py <checkpoint> <windows> <guidance>
CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/motif/checkpoint_ctx10s.pt")
N_WINDOWS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
GUIDANCE = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
DATA = os.path.expanduser("~/data")
OUT = "listening-tokens"
CHUNK = 60  # tokens, about 2s which is what it was trained to fill
SAVE_NOTES = 4  # only keep the notes of the first few windows, the rest just for stats


def ids_to_notes(tok, ids):
    # own temp file each time so a few runs can go at once
    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as f:
        path = f.name
    tok.decode(ids).to_midi().save(path)

    try:
        pm = pretty_midi.PrettyMIDI(path)
    finally:
        os.remove(path)

    return sorted([n.start, n.end, n.pitch, n.velocity] for inst in pm.instruments for n in inst.notes)


def pick_other_motif(pieces, piece, a, rng):
    # B comes from another piece and barely shares pitch classes with A,
    # so if B's notes show up after the switch it's because of B, not the key
    a_pc = {n[2] % 12 for n in a}

    for _ in range(30):
        for m in foreign_motifs(pieces, piece, 3, rng):
            if len({n[2] % 12 for n in m} & a_pc) <= 2:
                return [tuple(n) for n in m]
    return None


def only_cov(notes, m, other):
    # share of the motif's pitch classes that aren't in the other motif and got played
    mine = {n[2] % 12 for n in m} - {n[2] % 12 for n in other}
    if not mine:
        return 0.0
    return len(mine & {n[2] % 12 for n in notes}) / len(mine)


def run(model, tok, cfg, seed_notes, plan, seed):
    torch.manual_seed(seed)
    notes = [list(n) + [80] if len(n) == 3 else list(n) for n in seed_notes]
    gen_start = notes[-1][0]
    chunks = []

    for motifs in plan:
        mel = skyline_melody(notes)
        end = mel[-1][0]
        ctx = [n for n in mel if n[0] > end - cfg["context_seconds"]]
        gen = generate_guided(model, tok, mel, motifs, cfg, max_new_tokens=CHUNK, guidance=GUIDANCE)

        # new notes = whatever decodes from context+gen that wasn't already in the context
        ctx_ids = notes_to_ids(ctx, tok)
        before = Counter((round(n[0], 2), n[2]) for n in ids_to_notes(tok, ctx_ids))
        new = []

        for n in ids_to_notes(tok, ctx_ids + [t for t in gen if t != tok.eos_token_id]):
            k = (round(n[0], 2), n[2])
            if before[k]:
                before[k] -= 1
                continue
            new.append([n[0] + ctx[0][0], n[1] + ctx[0][0], n[2], n[3]])

        if not new:
            break

        chunks.append({"start": min(n[0] for n in new), "motifs": len(motifs), "new": len(new)})
        notes += new

    return notes, gen_start, chunks


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)

    tok = AutoTokenizer.from_pretrained("loubb/aria-medium-base", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained("loubb/aria-medium-base", trust_remote_code=True)
    model.load_state_dict(torch.load(CKPT))
    model = model.to("cuda").eval()

    root = os.path.join(DATA, "maestro-v3.0.0")
    pieces = load_pieces(root, os.path.join(root, "maestro-v3.0.0.csv"), "validation", os.path.join(DATA, "token-cache-validation.pkl"))
    cfg = CFG
    rng = random.Random(5)
    out_path = os.path.join(OUT, os.path.basename(CKPT).replace(".pt", f"_g{GUIDANCE:g}.json"))

    res = []
    while len(res) < N_WINDOWS:
        piece = rng.choice(pieces)
        w = sample_window(piece, cfg, tok, rng, need_motifs=True)
        if w is None:
            continue

        a = [tuple(n) for n in w["motif_cands"][0]]
        b = pick_other_motif(pieces, piece, a, rng)
        if b is None:
            continue

        # which motifs go in the prefix for each of the 12 chunks
        which = {"-": [], "A": [a], "B": [b], "AB": [a, b], "BA": [b, a]}
        labels = {
            "no motif": ["-"] * 12,
            "A A A": ["A"] * 12,
            "A B A cut": ["A"] * 4 + ["B"] * 4 + ["A"] * 4,
            "A B A blend": ["A"] * 3 + ["AB"] * 2 + ["B"] * 2 + ["BA"] * 2 + ["A"] * 3,
        }

        item = {"piece": piece["key"], "a": a, "b": list(b), "versions": []}

        for name, labs in labels.items():
            plan = [which[l] for l in labs]
            notes, gen_start, chunks = run(model, tok, cfg, w["context_notes"], plan, seed=len(res))
            for c, lab in zip(chunks, labs):
                c["label"] = lab

            # how much of A's and B's own pitch classes each chunk plays
            for i, c in enumerate(chunks):
                stop = chunks[i + 1]["start"] if i + 1 < len(chunks) else 1e9
                seg = [n for n in notes if c["start"] <= n[0] < stop]
                c["cov_a"] = only_cov(seg, a, b)
                c["cov_b"] = only_cov(seg, b, a)

            v = {"name": name, "gen_start": gen_start, "chunks": chunks}
            if len(res) < SAVE_NOTES:
                v["notes"] = notes
            item["versions"].append(v)

            mid = chunks[4:8]
            print(f"window {len(res)} {name}: B in middle chunks {sum(c['cov_b'] for c in mid) / max(len(mid), 1):.2f}, A {sum(c['cov_a'] for c in mid) / max(len(mid), 1):.2f}", flush=True)

        res.append(item)

        with open(out_path, "w") as f:
            json.dump(res, f)  # saved every window so a crash doesn't lose everything
