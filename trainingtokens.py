import json
import os
import sys

import torch
import torch.utils.checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from tokenstuff import MODEL, REV, CFG, load_pieces, relength_motifs, make_eval_windows, eval_token_model, train_token_model

# python trainingtokens.py train <name> [fresh] [transpose] [full] [long]
# python trainingtokens.py eval <checkpoint> ... [full] [long] [test]
# test = eval on maestro's test split, saved to eval_tokens_test.json so the validation numbers stay
# full = the context is all of the piano instead of just the melody
# long = 14 note motifs and 6 s targets
# epochs3 to train longer than 2
# exact = only motifs that repeat with the same steps and a similar rhythm, weight3 = motif notes count 3x in the loss
# variations = also train on spots where the motif comes back changed (needs exact)
# tunes = only motifs that last at least 2 s, the fast ones are mostly runs and the model spams them (needs exact)
# secs3 = motifs of any length that last about 3 s and fit in two octaves, instead of all the same note count (needs exact)
# cues = a cue token before every spot a motif starts, so it can be started live
# attn0.2 = also train a few heads to look at the prefix note each motif note copies, with that weight
# lead2 = with cues, the cue goes about 2 s before the motif instead of right at it, so live it comes in after a lead in
# clear = only spots where the motif is the top line and as loud as what's under it
# from=checkpoint_x.pt = start from that checkpoint instead of plain aria

DATA = os.environ.get("MOTIF_DATA", os.path.expanduser("~/data"))
ROOT = os.path.join(DATA, "maestro-v3.0.0")
CSV = os.path.join(ROOT, "maestro-v3.0.0.csv")
EVAL_N = 300


def get_eval_windows(tokenizer, val_pieces, cfg):
    # normal windows plus fresh ones where the motif isn't in the context yet,
    # the fresh ones are the ones that matter for switching
    return {
        "normal": make_eval_windows(val_pieces, cfg, tokenizer, n=EVAL_N),
        "fresh": make_eval_windows(val_pieces, {**cfg, "fresh": True}, tokenizer, n=EVAL_N),
    }


def load_model(ckpt=None):
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    if ckpt:
        model.load_state_dict(torch.load(ckpt))
    return model.to("cuda")


if __name__ == "__main__":
    mode = sys.argv[1]
    base_cfg = {**CFG, "full_context": "full" in sys.argv, "cues": "cues" in sys.argv}
    base_cfg["clear"] = "clear" in sys.argv
    base_cfg["topw"] = "topw" in sys.argv
    base_cfg["whole"] = "whole" in sys.argv
    base_cfg["under"] = next((float(a[5:]) for a in sys.argv if a.startswith("under")), 1.0)
    base_cfg["fill"] = next((float(a[4:]) for a in sys.argv if a.startswith("fill")), 0.0)
    base_cfg["lead"] = next((float(a[4:]) for a in sys.argv if a.startswith("lead") and a[4:]), 0.0)

    # long = 14 note motifs and 6 s targets instead of 7 and 2
    if "long" in sys.argv:
        base_cfg.update(motif_len=14, target_seconds=6.0)
    # ctx30 = train on 30 s of context instead of 10 so it can keep a phrase and the meter going
    ctx = next((float(a[3:]) for a in sys.argv if a.startswith("ctx")), 0)
    if ctx:
        base_cfg.update(context_seconds=ctx, max_seq_len=2048)
    exact = "exact" in sys.argv
    tunes = 2.0 if "tunes" in sys.argv else 0
    secs = next((float(a[4:]) for a in sys.argv if a.startswith("secs")), 0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    split = "test" if mode == "eval" and "test" in sys.argv else "validation"
    val_pieces = load_pieces(ROOT, CSV, split, os.path.join(DATA, f"token-cache-{split}.pkl"))
    if base_cfg["motif_len"] != 7 or exact:
        relength_motifs(val_pieces, base_cfg["motif_len"], exact, min_seconds=tunes, seconds=secs)
    windows = get_eval_windows(tokenizer, val_pieces, base_cfg)
    print(f"{len(windows['normal'])} normal, {len(windows['fresh'])} fresh eval windows", flush=True)

    if mode == "eval":
        res = {}

        for ckpt in [a for a in sys.argv[2:] if a not in ("full", "long", "exact", "tunes", "test", "cues", "clear", "topw", "whole") and not a.startswith(("secs", "ctx", "lead", "under", "fill", "lr"))]:
            model = load_model(ckpt if ckpt != "base" else None)
            name = os.path.basename(ckpt)
            res[name] = {k: eval_token_model(model, tokenizer, w, base_cfg) for k, w in windows.items()}

            for k, r in res[name].items():
                cue = f"  no cue {r['nocue']:.3f}" if "nocue" in r else ""
                print(f"{name:32} {k:6}  motifs {r['motifs']:.3f}  none {r['none']:.3f}  wrong {r['wrong']:.3f}  shifted {r['shifted']:.3f}{cue}", flush=True)

            del model
            torch.cuda.empty_cache()

        with open("eval_tokens_test.json" if split == "test" else "eval_tokens.json", "w") as f:
            json.dump(res, f, indent=2)

    else:
        name = sys.argv[2]
        cfg = {**base_cfg, "fresh": "fresh" in sys.argv, "transpose_prob": 0.5 if "transpose" in sys.argv else 0.0}
        cfg["motif_weight"] = next((float(a[6:]) for a in sys.argv if a.startswith("weight")), 1.0)
        cfg["handover"] = "handover" in sys.argv
        if cfg["handover"] and cfg["target_seconds"] <= 2.5:
            print("handover does nothing with short targets, it needs long", flush=True)
        cfg["variations"] = "variations" in sys.argv
        # cut0.9 / drop0.5 = more cuts right before a motif and fewer motifs dropped, so more examples have a cue in them
        cfg["motif_cut_prob"] = next((float(a[3:]) for a in sys.argv if a.startswith("cut")), cfg["motif_cut_prob"])
        cfg["motif_drop_max"] = next((float(a[4:]) for a in sys.argv if a.startswith("drop")), cfg["motif_drop_max"])
        cfg["attn"] = next((float(a[4:]) for a in sys.argv if a.startswith("attn")), 0.0)
        epochs = next((int(a[6:]) for a in sys.argv if a.startswith("epochs")), 2)
        print(cfg, epochs, flush=True)

        train_pieces = load_pieces(ROOT, CSV, "train", os.path.join(DATA, "token-cache-train.pkl"))
        if cfg["motif_len"] != 7 or exact:
            relength_motifs(train_pieces, cfg["motif_len"], exact, cfg["variations"], tunes, secs)
            print(sum(len(v) for p in train_pieces for v in p.get("variations", {}).values()), "variation spots", flush=True)
        model = load_model(next((a[5:] for a in sys.argv if a.startswith("from=")), None))
        if ctx:
            # 30 s examples don't fit in 16 GB otherwise, it spilled into normal ram and ran 14x slower.
            # aria's own gradient_checkpointing_enable breaks on this torch, so each layer gets wrapped here
            for layer in model.model.encode_layers:
                layer.forward = lambda *a, f=layer.forward, **k: torch.utils.checkpoint.checkpoint(f, *a, use_reentrant=False, **k)
            # no kv cache in training, otherwise the rerun adds the sequence to it a second time
            model.config.use_cache = False
        # lr3e-6 to fine-tune an already tuned model without it memorizing the training pieces
        lr = next((float(a[2:]) for a in sys.argv if a.startswith("lr")), 1e-5)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

        # picks the best epoch on the fresh windows since that's what switching needs
        history = train_token_model(model, tokenizer, train_pieces, windows["fresh"], cfg, optimizer,
                                    num_epochs=epochs, checkpoint_path=f"checkpoint_{name}.pt")

        with open(f"history_{name}.json", "w") as f:
            json.dump(history, f, indent=2)
