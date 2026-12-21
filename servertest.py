import json
import os
import shutil
import sys
import tempfile
import threading
import time
import types
import urllib.request
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError

# checks the study server's request handling without a gpu: the model, tokenizer and music code are fakes
# python servertest.py

tmp = tempfile.mkdtemp()
for name in ["torch", "transformers", "pretty_midi", "listeningtokens", "tokenstuff"]:
    sys.modules[name] = types.ModuleType(name)
sys.modules["transformers"].AutoModelForCausalLM = sys.modules["transformers"].AutoTokenizer = None
lt = sys.modules["listeningtokens"]
lt.PLACE, lt.FITTEMPO = True, False
tk = sys.modules["tokenstuff"]
tk.MODEL = tk.REV = tk.load_pieces = tk.relength_motifs = None
tk.CFG = {}
tk.sample_window = lambda p, cfg, tok, r: {"cut": 1, "context_notes": [[0.0, 0.5, 60, 80], [0.5, 1.0, 64, 80]]}


class Midi:
    def __init__(self):
        self.instruments = []

    def write(self, path):
        open(path, "w").write("")


sys.modules["pretty_midi"].PrettyMIDI = Midi
sys.modules["pretty_midi"].Instrument = lambda program: types.SimpleNamespace(notes=[])
sys.modules["pretty_midi"].Note = lambda **k: k


def fake_run(model, tok, cfg, ctx, plan, seed, timed, wait):
    notes = [list(n) for n in ctx]
    t = 0.0
    while plan:
        notes.append([notes[-1][0] + 0.5, notes[-1][0] + 1.0, 62, 80])
        t += 0.5
        wait(t, notes)
    return notes, 1.0, []


lt.run = fake_run
key = os.path.join(tmp, "key.json")
json.dump({"T1": {"A": "trained", "B": "base", "first": "A"}, "T2": {"A": "base", "B": "trained", "first": "B"}}, open(key, "w"))
os.environ["MOTIF_KEY"] = key
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server

server.run = fake_run
server.pieces = [{"key": "p"}]
server.cfg = server.gen_cfg = {}
server.tok = None
server.models = {"trained": None, "base": None}
server.menu = [[[0, 0.2, 60]]] * 6
server.about = {"checkpoint": "x"}
os.chdir(tmp)
srv = ThreadingHTTPServer(("127.0.0.1", 0), server.H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{srv.server_address[1]}"


def req(path, body=None, token="", raw=None, headers=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    r = urllib.request.Request(URL + path, data=data, headers={"X-Session": token, **(headers or {})}, method="POST" if data is not None or raw is not None else "GET")
    try:
        with urllib.request.urlopen(r) as x:
            return x.status, json.loads(x.read() or b"null") if "json" in x.headers.get("Content-Type", "") else None, x.headers
    except HTTPError as e:
        return e.code, json.loads(e.read() or b"null"), e.headers


fails = []


def check(what, got, want):
    if got != want:
        fails.append(f"{what}: got {got}, wanted {want}")


check("unknown code at order", req("/order?code=9999")[0], 404)
check("order", req("/order?code=T1")[1], {"first": "A"})
check("unknown code at start", req("/start", {"code": "9999", "system": "A"})[0], 404)
c, r, h = req("/start", {"code": "T1", "system": "A"})
check("start", c, 200)
tok = r["token"]
check("nosniff header", h.get("X-Content-Type-Options"), "nosniff")
check("frame header", h.get("Content-Security-Policy"), "frame-ancestors 'none'")
check("no version in server header", "Python" in (h.get("Server") or ""), False)
check("second start while running", req("/start", {"code": "T2", "system": "A"})[:2], (409, {"error": "a session is already running", "busy": True}))
time.sleep(0.3)
check("poll", req("/poll?since=0&play=0", token=tok)[0], 200)
check("poll without token", req("/poll?since=0&play=0")[0], 403)
check("poll with wrong token", req("/poll?since=0&play=0", token="x" * 22)[0], 403)
for bad in ["nan", "inf", "-inf", "-5", "1e9", "bad"]:
    check(f"play={bad}", req(f"/poll?since=0&play={bad}", token=tok)[0], 400)
for bad in ["nan", "-1", "1e9", "bad", "0.5"]:
    check(f"since={bad}", req(f"/poll?since={bad}&play=0", token=tok)[0], 400)
check("press without token", req("/press", {"slot": 1, "how": "drawn", "bpm": 100, "motif": [[0, 0.2, 60], [0.2, 0.4, 62]], "t": 1})[0], 403)
check("press", req("/press", {"slot": 1, "how": "drawn", "bpm": 100, "motif": [[0, 0.2, 60], [0.2, 0.4, 62]], "t": 1}, tok)[0], 200)
check("press with non list notes", req("/press", {"slot": 1, "how": "drawn", "bpm": 100, "motif": ["a", "b"], "t": 1}, tok)[0], 400)
check("press with nan pitch", req("/press", {"slot": 1, "how": "drawn", "bpm": 100, "motif": [[0, 0.2, None], [0.2, 0.4, 62]], "t": 1}, tok)[0], 400)
check("press with junk how", req("/press", {"slot": 1, "how": "<script>", "bpm": 100, "motif": None, "t": 1}, tok)[0], 400)
check("press with junk slot", req("/press", {"slot": "x" * 100, "how": None, "bpm": None, "motif": None, "t": 1}, tok)[0], 400)
check("pause", req("/pause", {"t": 1, "paused": True}, tok)[0], 200)
check("pause with junk", req("/pause", {"t": "x", "paused": 3}, tok)[0], 400)
check("bad json", req("/press", raw=b"{nope", token=tok)[0], 400)
check("json that isn't an object", req("/press", raw=b"[1,2]", token=tok)[0], 400)
check("body over 64 KB", req("/press", raw=b" " * 70000, token=tok)[0], 413)
check("end with nan stalled", req("/end", {"stalled": float("nan")} if False else None, tok, raw=b'{"stalled": NaN}')[0], 400)
check("end", req("/end", {"stalled": 1.5}, tok)[0], 200)
time.sleep(0.5)
logs = os.listdir("logs")
check("one log json", len([f for f in logs if f.endswith(".json")]), 1)
log = json.load(open(os.path.join("logs", [f for f in logs if f.endswith(".json")][0])))
check("logged presses", [(p["slot"], p["how"]) for p in log["presses"]], [(1, "drawn")])
check("logged stalled", log["stalled"], 1.5)
check("restart a finished system", req("/start", {"code": "T1", "system": "A"})[0], 409)

# two starts at once, only one gets through
res = []
ts = [threading.Thread(target=lambda: res.append(req("/start", {"code": "T2", "system": "A"})[0])) for _ in range(2)]
for t in ts:
    t.start()
for t in ts:
    t.join()
check("two starts at once", sorted(res), [200, 409])
for p in ["/server.py", "/study-key.json", "/logs/", "/codes.txt", "/../server.py", "/%2e%2e/server.py", "/vendor/../../server.py", "/vendor/%2e%2e/%2e%2e/server.py"]:
    check(f"GET {p}", req(p)[0], 404)
check("missing length", req("/press", raw=b"", token=tok, headers={"Content-Length": "abc"})[0], 400)

srv.shutdown()
shutil.rmtree(tmp, ignore_errors=True)
print("\n".join(fails) or "all passed")
sys.exit(1 if fails else 0)
