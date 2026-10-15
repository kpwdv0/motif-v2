import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tokenstuff import CFG, load_pieces, make_eval_windows, eval_token_model, train_token_model

# python trainingtokens.py train <name> [fresh] [transpose] [full]
# python trainingtokens.py eval <checkpoint> ... [full]
# full = the context is all of the piano instead of just the melody

MODEL_NAME = "loubb/aria-medium-base"
DATA = os.path.expanduser("~/data")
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
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if ckpt:
        model.load_state_dict(torch.load(ckpt))
    return model.to("cuda")


if __name__ == "__main__":
    mode = sys.argv[1]
    base_cfg = {**CFG, "full_context": "full" in sys.argv}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    val_pieces = load_pieces(ROOT, CSV, "validation", os.path.join(DATA, "token-cache-validation.pkl"))
    windows = get_eval_windows(tokenizer, val_pieces, base_cfg)
    print(f"{len(windows['normal'])} normal, {len(windows['fresh'])} fresh eval windows", flush=True)

    if mode == "eval":
        res = {}

        for ckpt in [a for a in sys.argv[2:] if a != "full"]:
            model = load_model(ckpt if ckpt != "base" else None)
            name = os.path.basename(ckpt)
            res[name] = {k: eval_token_model(model, tokenizer, w, base_cfg) for k, w in windows.items()}

            for k, r in res[name].items():
                print(f"{name:32} {k:6}  motifs {r['motifs']:.3f}  none {r['none']:.3f}  wrong {r['wrong']:.3f}  shifted {r['shifted']:.3f}", flush=True)

            del model
            torch.cuda.empty_cache()

        with open("eval_tokens.json", "w") as f:
            json.dump(res, f, indent=2)

    else:
        name = sys.argv[2]
        cfg = {**base_cfg, "fresh": "fresh" in sys.argv, "transpose_prob": 0.5 if "transpose" in sys.argv else 0.0}
        print(cfg, flush=True)

        train_pieces = load_pieces(ROOT, CSV, "train", os.path.join(DATA, "token-cache-train.pkl"))
        model = load_model()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)

        # picks the best epoch on the fresh windows since that's what switching needs
        history = train_token_model(model, tokenizer, train_pieces, windows["fresh"], cfg, optimizer,
                                    num_epochs=2, checkpoint_path=f"checkpoint_{name}.pt")

        with open(f"history_{name}.json", "w") as f:
            json.dump(history, f, indent=2)
