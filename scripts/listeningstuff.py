import json
import os
import sys
import tempfile

import pretty_midi
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from motifsteer.motifs import loadnotes, skyline_melody
import torch.nn.functional as F

from training.attention_baseline import BlockWithMotifAttention, generate_with_motif_switching, motif_notes_to_vector, notes_to_token_ids
from motifsteer import paths

# same seed, three versions: A A A, A B A with a hard cut, A B A blended
# if A A A and A B A come out the same the model isn't listening to the motif

MODEL_NAME = "loubb/aria-medium-base"
CKPT = "checkpoint_epochs_v2_epoch1.pt"
PATH = os.path.join(paths.DATA, "maestro-v3.0.0/2018/MIDI-Unprocessed_Recital1-3_MID--AUDIO_01_R1_2018_wav--1.midi")
OUT = "listening"
SEG = 100
FADE = 40
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0

motif_a = [(0.0, 0.3, 60), (0.3, 0.6, 64), (0.6, 0.9, 67), (0.9, 1.2, 60)]  # C-E-G-C
motif_b = [(0.0, 0.2, 72), (0.2, 0.4, 69), (0.4, 0.6, 65), (0.6, 0.8, 60)]  # descending, higher


def ids_to_notes(tokenizer, ids):
    # decode gives a mido file, go through a temp file to get pretty_midi
    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as tmp:
        tmp_path = tmp.name
    tokenizer.decode(ids).to_midi().save(tmp_path)

    try:
        midi = pretty_midi.PrettyMIDI(tmp_path)
    finally:
        os.remove(tmp_path)

    return sorted([n.start, n.end, n.pitch, n.velocity] for inst in midi.instruments for n in inst.notes)


def token_time(tokenizer, ids, k):
    # roughly when token k happens = last note onset before it
    notes = ids_to_notes(tokenizer, ids[:k])
    return notes[-1][0] if notes else 0.0


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model.model.encode_layers[14] = BlockWithMotifAttention(model.model.encode_layers[14], model.config.hidden_size)
    model.load_state_dict(torch.load(paths.ckpt(CKPT)))
    model = model.to("cuda")
    block = model.model.encode_layers[14]
    print(f"loaded {os.path.basename(CKPT)}, gate = {torch.sigmoid(block.motif_attn.gate).item():.3f}")

    seed_notes = skyline_melody(loadnotes(PATH))[:100]
    seed_ids = notes_to_token_ids(seed_notes, tokenizer)[:, :512]

    versions = [
        ("AAA", [motif_a, motif_a, motif_a], 0),
        ("ABA cut", [motif_a, motif_b, motif_a], 0),
        ("ABA blend", [motif_a, motif_b, motif_a], FADE),
    ]

    res = {"seg": SEG, "fade": FADE, "seed": SEED, "versions": []}

    for name, motifs, fade in versions:
        torch.manual_seed(SEED)  # same sampling luck for every version
        ids, start = generate_with_motif_switching(model, tokenizer, block, seed_notes, motifs, tokens_per_segment=SEG, fade=fade, seed_ids=seed_ids)
        ids = ids[0].tolist()

        switches = [token_time(tokenizer, ids, start + i * SEG) for i in range(1, len(motifs))]
        fades = [[token_time(tokenizer, ids, start + i * SEG - fade // 2), token_time(tokenizer, ids, start + i * SEG + fade // 2)]
                 for i in range(1, len(motifs))] if fade else []

        res["versions"].append({
            "name": name,
            "ids": ids,
            "notes": ids_to_notes(tokenizer, ids),
            "gen_start": token_time(tokenizer, ids, start),
            "switches": switches,
            "fades": fades,
        })

        tokenizer.decode(ids).to_midi().save(os.path.join(OUT, f"seed{SEED}_{name.replace(' ', '_')}.mid"))
        print(f"{name}: {len(ids) - start} new tokens")

    # first token where each version stops matching A A A
    base = res["versions"][0]["ids"]
    for v in res["versions"][1:]:
        diff = next((i for i, (a, b) in enumerate(zip(base, v["ids"])) if a != b), None)
        v["differs_at"] = diff
        print(f"{v['name']} vs AAA: " + ("identical" if diff is None else f"splits off at token {diff}"))

    # how much does A vs B actually change the next token odds, on the A A A output
    ids = torch.tensor([base]).cuda()
    probs = []

    for m in [motif_a, motif_b]:
        block.motif_vectors = motif_notes_to_vector(m, tokenizer, model).view(1, 1, -1)
        with torch.no_grad():
            probs.append(F.softmax(model(ids)[0][0].float(), dim=-1))

    block.motif_vectors = None
    tv = 0.5 * (probs[0] - probs[1]).abs().sum(-1)  # 0 = same odds, 1 = totally different
    same_top = (probs[0].argmax(-1) == probs[1].argmax(-1)).float().mean()

    res["odds_change"] = {"mean": tv.mean().item(), "max": tv.max().item(), "same_top": same_top.item()}
    print(f"A vs B odds change: mean {tv.mean().item():.4f}, max {tv.max().item():.4f}, same top token {same_top.item():.1%}")

    with open(os.path.join(OUT, f"seed{SEED}.json"), "w") as f:
        json.dump(res, f)
