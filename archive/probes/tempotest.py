import json
import os
import random
from collections import Counter

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

import motifsteer.generate as lt
from motifsteer.tokens import CFG, load_pieces, relength_motifs, sample_window, notes_to_ids, with_motifs

# is the tempo bad because of the chunks or because of the fine-tuning?
# same seeds as listeningtokens, each one played a few ways: plain aria and our model, all in one go or in chunks
# python tempotest.py <checkpoint> <windows> <guidance> full long exact

TOKENS = 12 * lt.CHUNK  # same amount of music as the chunked runs


@torch.no_grad()
def sample(model, tok, ctx_ids, motif):
    # like generate_mix but it can't end the piece, the chunked runs never stop either
    window = {"context": torch.tensor(ctx_ids), "target": torch.zeros(0, dtype=torch.long)}
    inputs = [window["context"]]
    if motif:
        inputs.append(torch.cat([with_motifs(window, [motif], tok)["prefix"], window["context"]]))
    caches = [DynamicCache() for _ in inputs]
    outs = [model(x.unsqueeze(0).to("cuda"), past_key_values=c, use_cache=True, return_dict=True) for x, c in zip(inputs, caches)]
    res = []

    for _ in range(TOKENS):
        logits = outs[0].logits[:, -1].float()
        if motif:
            logits = logits + lt.GUIDANCE * (outs[1].logits[:, -1].float() - logits)
        logits[:, tok.eos_token_id] = -1e9

        nxt = torch.multinomial(F.softmax(logits / 0.9, dim=-1), 1)
        res.append(nxt.item())
        outs = [model(nxt, past_key_values=c, use_cache=True, return_dict=True) for c in caches]

    return res


def one_go(model, tok, cfg, seed_notes, motif, seed):
    torch.manual_seed(seed)
    notes = [list(n) + [80] if len(n) == 3 else list(n) for n in seed_notes]
    end = notes[-1][0]
    ctx = [n for n in notes if n[0] > end - cfg["context_seconds"]]

    ctx_ids = notes_to_ids(ctx, tok)
    gen = sample(model, tok, ctx_ids, motif)

    # same trick as listeningtokens, keep what wasn't already in the context
    before = Counter((round(n[0], 2), n[2]) for n in lt.ids_to_notes(tok, ctx_ids))
    new = []
    for n in lt.ids_to_notes(tok, ctx_ids + [t for t in gen if t != tok.eos_token_id]):
        k = (round(n[0], 2), n[2])
        if before[k]:
            before[k] -= 1
            continue
        new.append([n[0] + ctx[0][0], n[1] + ctx[0][0], n[2], n[3]])

    return notes + new, end


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained("loubb/aria-medium-base", trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained("loubb/aria-medium-base", trust_remote_code=True).to("cuda").eval()
    ours = AutoModelForCausalLM.from_pretrained("loubb/aria-medium-base", trust_remote_code=True)
    ours.load_state_dict(torch.load(lt.CKPT))
    ours = ours.to("cuda").eval()

    root = os.path.join(lt.DATA, "maestro-v3.0.0")
    pieces = load_pieces(root, os.path.join(root, "maestro-v3.0.0.csv"), "validation", os.path.join(lt.DATA, "token-cache-validation.pkl"))
    cfg = {**CFG, "full_context": True, "motif_len": 14, "target_seconds": 6.0}
    relength_motifs(pieces, 14, True)

    # picks the same windows and motifs as listeningtokens
    rng = random.Random(5)
    res = []
    while len(res) < lt.N_WINDOWS:
        piece = rng.choice(pieces)
        w = sample_window(piece, cfg, tok, rng, need_motifs=True)
        if w is None:
            continue
        a = [tuple(n) for n in w["motif_cands"][0]]
        b = lt.pick_other_motif(pieces, piece, a, rng)
        if b is None:
            continue

        item = {"piece": piece["key"], "a": a, "b": list(b), "versions": []}
        seed = w["context_notes"]
        cut = seed[-1][0]

        # what the real piece did next
        real = [list(n) for n in piece["raw"] if cut - 10 < n[0] < cut + 70]
        item["versions"].append({"name": "real piece", "gen_start": cut, "chunks": [], "notes": real})

        for name, model, chunked, motif in [("aria one go", base, False, None), ("aria chunks", base, True, None),
                                            ("ours one go", ours, False, None), ("ours chunks", ours, True, None),
                                            ("ours one go, A on", ours, False, a)]:
            if chunked:
                notes, start, chunks = lt.run(model, tok, cfg, seed, [[]] * 12, seed=len(res))
            else:
                notes, start = one_go(model, tok, cfg, seed, motif, len(res))
                chunks = []
            item["versions"].append({"name": name, "gen_start": start, "chunks": chunks, "notes": notes})
            print(f"window {len(res)} {name}: {len(notes) - len(seed)} notes, {notes[-1][0] - start:.0f} s", flush=True)

        res.append(item)
        with open(os.path.join(lt.OUT, "tempotest.json"), "w") as f:
            json.dump(res, f)
