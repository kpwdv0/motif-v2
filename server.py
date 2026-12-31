import hashlib
import json
import math
import os
import random
import re
import secrets
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pretty_midi
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import listeningtokens as lt
from listeningtokens import run
from tokenstuff import MODEL, REV, CFG, load_pieces, relength_motifs, sample_window


AHEAD = 2.0
LIMIT = 900.0
MAX_LEN = 5.0
RATE = 50
CKPT_SHA = "3bf27e3aa437963f9ff2940a95a473b9de209c37cc2dab2c2083ddc4169bccc2"
DATA = os.environ.get("MOTIF_DATA", os.path.expanduser("~/data"))
HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "site", "index.html")
OPEN = os.environ.get("MOTIF_OPEN")
KEY = os.environ.get("MOTIF_KEY", os.path.join(HERE, "study-key.json"))
lt.FADE = True
PUSH = {k: getattr(lt, k) for k in ["GUIDANCE", "FINISH", "LAND", "PROG", "AHEAD"]}
PLAIN = {"GUIDANCE": 1.0, "FINISH": 0.0, "LAND": 0, "PROG": False, "AHEAD": False}
s = {"on": False}


def assign(code):
    return json.load(open(KEY)).get(code)


def save_midi(notes, path):
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    for a, b, p, v, *_ in notes:
        if a >= 0:
            inst.notes.append(pretty_midi.Note(velocity=int(v), pitch=int(p), start=a, end=max(b, a + 0.05)))
    pm.instruments.append(inst)
    pm.write(path)


def generate():
    plan = [(LIMIT, [], "-")]

    def wait(t, notes):
        with lock:
            s["notes"] = [[n[0] - s["gen0"], n[1] - s["gen0"], n[2], n[4] if len(n) > 4 else n[3]] + n[5:6] for n in notes if n[0] > s["gen0"]]
            s["ready"] = t
        while not s["end"]:
            with lock:
                if time.time() - s["seen"] > 15:
                    s["end"] = True
                while s["todo"]:
                    m = s["todo"].pop(0)
                    plan[-1:] = [(t, plan[-1][1], plan[-1][2]), (LIMIT, [] if m is None else [(m, 1)], "-")]
                if t - s["play"] <= AHEAD:
                    return t - s["play"]
            time.sleep(0.02)
        plan.clear()

    chunks = None
    used = PLAIN if s["model"] == "base" else PUSH
    for k, v in used.items():
        setattr(lt, k, v)
    try:
        chunks = run(models[s["model"]], tok, gen_cfg, s["ctx"], plan, int(s["started"]), timed=True, wait=wait)[2]
    except Exception as e:
        s["error"] = repr(e)
        raise
    finally:
        with lock:
            os.makedirs("logs", exist_ok=True)
            name = os.path.join("logs", f"{s['code']}_{s['system']}_{int(s['started'])}")
            log = {k: s.get(k) for k in ["code", "system", "started", "piece", "cut", "presses", "pauses", "played", "stalled", "notes", "error"]}
            log.update(about, chunks=chunks, used=used)
            with open(name + ".json", "w") as f:
                json.dump(log, f, default=str)
            save_midi([n for n in s["notes"] if n[0] <= s["played"]], name + ".mid")
            s["on"] = False


def num(x, lo, hi):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not lo <= x <= hi:
        return None
    return float(x)


def arg(q, k, lo, hi):
    try:
        return num(float(q[k]), lo, hi)
    except (KeyError, ValueError):
        return None


def motif(m):
    if not isinstance(m, list) or not 2 <= len(m) <= 40 or not all(isinstance(x, list) and len(x) == 3 for x in m):
        return None
    if any(num(x[0], 0, 60) is None or num(x[1], 0, 60) is None or x[1] < x[0] or num(x[2], 21, 108) is None or x[2] != int(x[2]) for x in m):
        return None
    t0 = min(x[0] for x in m)
    return [(float(x[0]) - t0, float(x[1]) - t0, int(x[2])) for x in m]


def done(code, system):
    return os.path.isdir("logs") and any(f.startswith(f"{code}_{system}_") and f.endswith(".json") for f in os.listdir("logs"))


def limited(bucket, rate, now):
    bucket[0] = min(rate, bucket[0] + (now - bucket[1]) * rate)
    bucket[1] = now
    if bucket[0] < 1:
        return True
    bucket[0] -= 1
    return False


lock = threading.Lock()
hits = [RATE, time.time()]
bad = []


class H(BaseHTTPRequestHandler):
    timeout = 10
    server_version = ""
    sys_version = ""

    def version_string(self):
        return ""

    def reply(self, body, code=200, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass

    def mine(self):
        t = self.headers.get("X-Session", "")
        return bool(s.get("token")) and secrets.compare_digest(t.encode(), s["token"].encode())

    def guess(self, code):
        now = time.time()
        bad[:] = [x for x in bad if now - x < 3600]
        if len(bad) >= 30:
            self.reply({"error": "too many wrong codes, ask the researcher"}, 429)
            return True
        if assign(code) is None:
            bad.append(now)
            self.reply({"error": "that code isn't on the list, check it and try again"}, 404)
            return True
        return False

    def do_GET(self):
        with lock:
            if limited(hits, RATE, time.time()):
                return self.reply({"error": "slow down"}, 429)
        try:
            self.get()
        except Exception:
            traceback.print_exc()
            self.reply({"error": "server error"}, 500)

    def do_POST(self):
        with lock:
            if limited(hits, RATE, time.time()):
                return self.reply({"error": "slow down"}, 429)
        try:
            self.post()
        except Exception:
            traceback.print_exc()
            self.reply({"error": "server error"}, 500)

    def get(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/":
            with open(PAGE, "rb") as f:
                return self.reply(f.read(), kind="text/html; charset=utf-8")
        if u.path == "/motifs":
            return self.reply(random.sample(menu, 6))
        if u.path == "/poll":
            with lock:
                if not self.mine():
                    return self.reply({"error": "not your session"}, 403)
                since = arg(q, "since", 0, len(s["notes"]))
                play = arg(q, "play", s["play"] - 0.5, min(LIMIT, time.time() - s["started"] + 1))
                if since is None or since != int(since) or play is None:
                    return self.reply({"error": "bad since or play"}, 400)
                if s["on"]:
                    s["play"] = s["played"] = max(play, s["play"])
                    s["seen"] = time.time()
                return self.reply({"on": s["on"], "ready": s.get("ready", 0), "notes": s["notes"][int(since):], "marks": lt.PLACE, "error": s.get("error")})
        if u.path == "/order":
            code = q.get("code", "")
            with lock:
                if self.guess(code):
                    return
            return self.reply({"first": assign(code)["first"]})
        if u.path.startswith("/vendor/"):
            root = os.path.join(HERE, "site", "vendor")
            f = os.path.normpath(os.path.join(root, u.path[len("/vendor/"):]))
            if f.startswith(root + os.sep) and os.path.isfile(f):
                with open(f, "rb") as x:
                    return self.reply(x.read(), kind="audio/mpeg" if f.endswith(".mp3") else "text/javascript")
        self.reply({"error": "not found"}, 404)

    def post(self):
        if self.path not in ("/start", "/press", "/pause", "/end"):
            return self.reply({"error": "not found"}, 404)
        n = self.headers.get("Content-Length", "")
        if not n.isdigit():
            return self.reply({"error": "missing length"}, 400)
        if int(n) > 65536:
            return self.reply({"error": "too big"}, 413)
        try:
            d = json.loads(self.rfile.read(int(n)) or "{}")
        except ValueError:
            return self.reply({"error": "bad json"}, 400)
        if not isinstance(d, dict):
            return self.reply({"error": "bad json"}, 400)

        if self.path == "/start":
            code, system = d.get("code"), d.get("system")
            if not isinstance(code, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,20}", code) or system not in ("A", "B"):
                return self.reply({"error": "bad participant code or system"}, 400)
            with lock:
                if self.guess(code):
                    return
                if s["on"]:
                    return self.reply({"error": "a session is already running", "busy": True}, 409)
                if done(code, system):
                    return self.reply({"error": f"system {system} is already done for this code"}, 409)
                if OPEN:
                    o = json.load(open(OPEN))
                    piece, cut, ctx = o["piece"], o["cut"], o["ctx"]
                else:
                    r = random.Random(code)
                    w = None
                    while w is None:
                        p = r.choice(pieces)
                        w = sample_window(p, cfg, tok, r)
                    piece, cut, ctx = p["key"], w["cut"], w["context_notes"]
                s.clear()
                s.update(on=True, end=False, code=code, system=system, model=assign(code)[system], started=time.time(), seen=time.time(), token=secrets.token_urlsafe(16),
                         piece=piece, cut=cut, ctx=ctx, gen0=ctx[-1][0], play=0.0, played=0.0, ready=0.0, stalled=0.0, notes=[], todo=[], presses=[], pauses=[])
                threading.Thread(target=generate, daemon=True).start()
                return self.reply({"ok": True, "token": s["token"]})

        with lock:
            if not self.mine():
                return self.reply({"error": "not your session"}, 403)
            if not s["on"]:
                return self.reply({"error": "not running"}, 400)
            t = num(d.get("t"), 0, LIMIT)
            if self.path == "/press":
                slot, how, bpm, m = d.get("slot"), d.get("how"), d.get("bpm"), d.get("motif")
                if slot not in (1, 2, "none") or how not in ("drawn", None) or (bpm is not None and num(bpm, 40, 240) is None) or t is None:
                    return self.reply({"error": "bad press"}, 400)
                if m is not None:
                    m = motif(m)
                    if m is None:
                        return self.reply({"error": "bad motif"}, 400)
                    if max(x[1] for x in m) > MAX_LEN + 0.01:
                        return self.reply({"error": "motif is longer than 5 s"}, 400)
                drawn = m
                if m is not None and lt.FITTEMPO and bpm is not None:
                    g = s["gen0"]
                    m = lt.fit_tempo(s["ctx"] + [[n[0] + g, n[1] + g, n[2], n[3]] for n in s["notes"]], m, 60 / bpm)
                s["presses"].append({"t": t, "slot": slot, "how": how, "bpm": bpm, "drawn": drawn, "motif": m})
                s["todo"].append(m)
                return self.reply({"ok": True, "motif": m})
            if self.path == "/pause":
                if t is None or not isinstance(d.get("paused"), bool):
                    return self.reply({"error": "bad pause"}, 400)
                s["pauses"].append({"t": t, "paused": d["paused"]})
                return self.reply({"ok": True})
            stalled = num(d.get("stalled", 0), 0, LIMIT)
            if stalled is None:
                return self.reply({"error": "bad stalled"}, 400)
            s["stalled"] = stalled
            s["end"] = True
            return self.reply({"ok": True})


if __name__ == "__main__":
    ckpt, port = sys.argv[1], int(sys.argv[2])
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    models = {"base": AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True).to("cuda", torch.bfloat16).eval()}
    models["trained"] = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    sha = hashlib.sha256(open(ckpt, "rb").read()).hexdigest()
    if CKPT_SHA and sha != CKPT_SHA:
        sys.exit(f"checkpoint sha256 is {sha}, not CKPT_SHA")
    models["trained"].load_state_dict(torch.load(ckpt, weights_only=True))
    models["trained"] = models["trained"].to("cuda", torch.bfloat16).eval()

    root = os.path.join(DATA, "maestro-v3.0.0")
    pieces = load_pieces(root, os.path.join(root, "maestro-v3.0.0.csv"), "test", os.path.join(DATA, "token-cache-test.pkl"))
    cfg = {**CFG, "full_context": lt.FULL}
    if lt.LONG:
        cfg.update(motif_len=14, target_seconds=6.0)
    if lt.LONG or lt.EXACT:
        relength_motifs(pieces, cfg["motif_len"], lt.EXACT, min_seconds=lt.TUNES, seconds=lt.SECS)
    gen_cfg = {**cfg, "context_seconds": lt.CTX} if lt.CTX else cfg
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip() or None
    about = {"checkpoint": ckpt, "sha256": sha, "git": git, "args": sys.argv[1:], "gen_cfg": gen_cfg,
             "lt": {k: v for k, v in vars(lt).items() if k.isupper() and isinstance(v, (int, float, str, bool, type(None)))}}

    menu = []
    for p in pieces:
        for k, ps in p["motifs"].items():
            n = p.get("lens", {}).get(k, cfg["motif_len"])
            m = p["melody"][ps[0]:ps[0] + n]
            ok = len(m) == n and m[-1][1] - m[0][0] <= MAX_LEN and max(x[2] for x in m) - min(x[2] for x in m) <= 24
            if ok and min(x[1] - x[0] for x in m) >= 0.08 and max(abs(x[2] - y[2]) for x, y in zip(m, m[1:])) <= 12:
                menu.append([[a - m[0][0], b - m[0][0], c] for a, b, c in m])
    print(ckpt, about["sha256"][:12], "key", KEY, "with", len(json.load(open(KEY))), "codes", flush=True)
    print("settings", json.dumps(about["lt"]), flush=True)
    print(len(menu), "menu motifs, listening on", port, flush=True)
    ThreadingHTTPServer.request_queue_size = 64
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
