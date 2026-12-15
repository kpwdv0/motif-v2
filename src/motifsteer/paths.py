import os

# maestro and the token caches go in DATA, checkpoints in MODELS, keshav's metric code in YINYANG
DATA = os.environ.get("MOTIF_DATA", os.path.expanduser("~/data"))
MODELS = os.environ.get("MOTIF_MODELS", ".")
YINYANG = os.environ.get("YINYANG", os.path.expanduser("~/YinYang2"))


def ckpt(p):
    # a checkpoint name that isn't in the current folder gets looked for in MODELS
    return p if os.path.exists(p) else os.path.join(MODELS, p)
