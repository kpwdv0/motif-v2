import csv
import datetime
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys

import yaml

# python run.py configs/<file>.yaml, or python run.py <stage> <the same words the script takes>
# each run gets motif-runs/<date>_<stage>_<name>/ with its config, commit, versions and log, and a row in results/runs.csv
STAGES = {"sft": "training.sft", "tries": "training.make_tries", "grpo": "training.grpo", "dpo": "training.dpo",
          "eval": "eval.live_generate", "score": "eval.score_continuity", "study": "study.server"}

if sys.argv[1].endswith(".yaml"):
    cfg = yaml.safe_load(open(sys.argv[1]))
else:
    cfg = {"stage": sys.argv[1], "name": "adhoc", "args": sys.argv[2:]}
stage, args = cfg["stage"], [str(a) for a in cfg["args"]]
if stage not in STAGES:
    sys.exit(f"unknown stage: {stage}, pick one of {', '.join(STAGES)}")

stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M")
out = os.path.join("motif-runs", f"{stamp}_{stage}_{cfg['name']}")
os.makedirs(out, exist_ok=True)
if sys.argv[1].endswith(".yaml"):
    shutil.copy(sys.argv[1], out)
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
versions = {}
for p in ("torch", "transformers", "pretty_midi", "numpy"):
    try:
        versions[p] = importlib.metadata.version(p)
    except importlib.metadata.PackageNotFoundError:
        pass
cmds = [[sys.executable, "-m", STAGES[stage]] + args]
if stage == "eval" and cfg.get("score"):
    # same file name live_generate saves to
    ckpt, g = args[0], args[2]
    res = os.path.join("listening-tokens", "live_" + os.path.basename(ckpt).replace(".pt", "") + "_g" + g + "".join("_" + x for x in args[3:]) + ".json")
    cmds.append([sys.executable, "-m", STAGES["score"], res])

with open(os.path.join(out, "info.yaml"), "w") as f:
    yaml.safe_dump({"stage": stage, "name": cfg["name"], "commands": [" ".join(c[1:]) for c in cmds], "commit": commit + ("-dirty" if dirty else ""),
                    "python": platform.python_version(), "versions": versions, "started": stamp}, f, sort_keys=False)

code = 0
with open(os.path.join(out, "log.txt"), "w") as log:
    for c in cmds:
        p = subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
        code = p.wait()
        if code:
            break

new = not os.path.exists("results/runs.csv")
with open("results/runs.csv", "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["started", "stage", "name", "command", "commit", "folder", "exit", "consistency", "diversity", "b_in_8s", "motif_per_min", "notes_per_s", "freeze_s", "source"])
    # the score columns get filled in by hand from the log for now
    w.writerow([stamp, stage, cfg["name"], " ".join(cmds[0][2:]), commit + ("-dirty" if dirty else ""), out, code] + [""] * 7)
sys.exit(code)
