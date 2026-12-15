import json
import os
import random
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pretty_midi
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import listeningtokens as lt
from listeningtokens import run
from tokenstuff import MODEL, REV, CFG, load_pieces, relength_motifs, sample_window

# the site for the study: one person at a time, music keeps going and they drop motifs in or pause whenever.
# system A and B are our model and plain aria with the exact same generation, which is which gets picked per code
# and only written to KEY, so the logs don't say
# python server.py <checkpoint> <port> <guidance> [listeningtokens options]
# browsers only let a page use a midi keyboard on https or localhost, so open it through ssh -L or tailscale serve

AHEAD = 2.0
LIMIT = 900.0  # longest session, seconds
MAX_LEN = 5.0  # longest motif, seconds
DATA = os.environ.get("MOTIF_DATA", os.path.expanduser("~/data"))
HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "site", "index.html")
KEY = os.path.join(HERE, "study-key.json")
# plan items are (motif, weight) here
lt.FADE = True
s = {"on": False}


def assign(code):
    # codes come in pairs, the second of a pair gets the opposite of the first so it's half and half
    key = json.load(open(KEY)) if os.path.exists(KEY) else {}
    if code not in key:
        last = list(key.values())[-1]["A"] if key else None
        a = rng.choice(["trained", "base"]) if len(key) % 2 == 0 else {"trained": "base", "base": "trained"}[last]
        key[code] = {"A": a, "B": {"trained": "base", "base": "trained"}[a]}
        with open(KEY, "w") as f:
            json.dump(key, f, indent=1)
    return key[code]


def save_midi(notes, path):
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    for a, b, p, v in notes:
        if a >= 0:
            inst.notes.append(pretty_midi.Note(velocity=int(v), pitch=int(p), start=a, end=max(b, a + 0.05)))
    pm.instruments.append(inst)
    pm.write(path)


def generate():
    plan = [(LIMIT, [], "-")]

    def wait(t, notes):
        s["notes"] = [[n[0] - s["gen0"], n[1] - s["gen0"], n[2], n[3]] for n in notes if n[0] > s["gen0"]]
        s["ready"] = t
        while not s["end"]:
            if time.time() - s["seen"] > 15:
                s["end"] = True  # tab got closed
            while s["todo"]:
                m = s["todo"].pop(0)
                plan[-1:] = [(t, plan[-1][1], plan[-1][2]), (LIMIT, [] if m is None else [(m, 1)], "-")]
            # holds here while paused too, since the playback clock stops
            if t - s["play"] <= AHEAD:
                return
            time.sleep(0.02)
        plan.clear()

    run(models[s["model"]], tok, cfg, s["ctx"], plan, int(s["started"]), timed=True, wait=wait)

    os.makedirs("logs", exist_ok=True)
    name = os.path.join("logs", f"{s['code']}_{s['system']}_{int(s['started'])}")
    log = {k: s[k] for k in ["code", "system", "started", "presses", "pauses", "played", "stalled", "notes"]}
    log["settings"] = sys.argv[3:]
    with open(name + ".json", "w") as f:
        json.dump(log, f)
    save_midi([n for n in s["notes"] if n[0] <= s["played"]], name + ".mid")
    s["on"] = False


class H(BaseHTTPRequestHandler):
    def reply(self, body, code=200, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/":
            with open(PAGE, "rb") as f:
                return self.reply(f.read(), kind="text/html; charset=utf-8")
        if u.path == "/motifs":
            return self.reply(random.sample(menu, 6))
        if u.path == "/poll":
            if s["on"]:
                s["play"] = s["played"] = float(q.get("play", 0))
                s["seen"] = time.time()
            return self.reply({"on": s["on"], "ready": s.get("ready", 0), "notes": s.get("notes", [])[int(q.get("since", 0)):]})
        if u.path.startswith("/vendor/"):
            # tone.js and the piano samples, served from here so the page never loads anything from other sites
            root = os.path.join(HERE, "site", "vendor")
            f = os.path.normpath(os.path.join(root, u.path[len("/vendor/"):]))
            if f.startswith(root + os.sep) and os.path.isfile(f):
                with open(f, "rb") as x:
                    return self.reply(x.read(), kind="audio/mpeg" if f.endswith(".mp3") else "text/javascript")
        self.reply({"error": "not found"}, 404)

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or "{}")
        if self.path == "/start":
            if s["on"]:
                return self.reply({"error": "a session is already running"}, 409)
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,20}", d.get("code", "")) or d.get("system") not in ("A", "B"):
                return self.reply({"error": "bad participant code or system"}, 400)
            # same starting music for both systems of one code
            r = random.Random(d["code"])
            w = None
            while w is None:
                w = sample_window(r.choice(pieces), cfg, tok, r)
            s.clear()
            s.update(on=True, end=False, code=d["code"], system=d["system"], model=assign(d["code"])[d["system"]], started=time.time(), seen=time.time(),
                     ctx=w["context_notes"], gen0=w["context_notes"][-1][0], play=0.0, played=0.0, ready=0.0, stalled=0.0, notes=[], todo=[], presses=[], pauses=[])
            threading.Thread(target=generate, daemon=True).start()
            return self.reply({"ok": True})

        if not s["on"]:
            return self.reply({"error": "not running"}, 400)
        if self.path == "/press":
            m = d.get("motif")
            if m is not None:
                if not 2 <= len(m) <= 40 or not all(21 <= x[2] <= 108 for x in m):
                    return self.reply({"error": "bad motif"}, 400)
                t0 = min(x[0] for x in m)
                m = [(float(x[0]) - t0, float(x[1]) - t0, int(x[2])) for x in m]
                if max(x[1] for x in m) > MAX_LEN + 0.01:
                    return self.reply({"error": "motif is longer than 5 s"}, 400)
            s["presses"].append({"t": d.get("t"), "slot": d.get("slot"), "how": d.get("how"), "motif": m})
            s["todo"].append(m)
            return self.reply({"ok": True})
        if self.path == "/pause":
            s["pauses"].append({"t": d.get("t"), "paused": d.get("paused")})
            return self.reply({"ok": True})
        if self.path == "/end":
            s["stalled"] = d.get("stalled", 0)
            s["end"] = True
            return self.reply({"ok": True})
        self.reply({"error": "not found"}, 404)


if __name__ == "__main__":
    ckpt, port = sys.argv[1], int(sys.argv[2])
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    models = {"base": AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True).to("cuda", torch.bfloat16).eval()}
    models["trained"] = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    models["trained"].load_state_dict(torch.load(ckpt))
    models["trained"] = models["trained"].to("cuda", torch.bfloat16).eval()

    # test split, nothing got tuned on it
    root = os.path.join(DATA, "maestro-v3.0.0")
    pieces = load_pieces(root, os.path.join(root, "maestro-v3.0.0.csv"), "test", os.path.join(DATA, "token-cache-test.pkl"))
    cfg = {**CFG, "full_context": lt.FULL}
    if lt.LONG:
        cfg.update(motif_len=14, target_seconds=6.0)
    if lt.LONG or lt.EXACT:
        relength_motifs(pieces, cfg["motif_len"], lt.EXACT, min_seconds=lt.TUNES, seconds=lt.SECS)
    rng = random.Random()

    # the menu is motifs from those pieces that fit in 5 s and the 2 octave roll, without grace notes or big jumps
    menu = []
    for p in pieces:
        for k, ps in p["motifs"].items():
            n = p.get("lens", {}).get(k, cfg["motif_len"])
            m = p["melody"][ps[0]:ps[0] + n]
            ok = len(m) == n and m[-1][1] - m[0][0] <= MAX_LEN and max(x[2] for x in m) - min(x[2] for x in m) <= 24
            if ok and min(x[1] - x[0] for x in m) >= 0.08 and max(abs(x[2] - y[2]) for x, y in zip(m, m[1:])) <= 12:
                menu.append([[a - m[0][0], b - m[0][0], c] for a, b, c in m])
    print(len(menu), "menu motifs, listening on", port, flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
