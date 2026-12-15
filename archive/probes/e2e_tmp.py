import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

U = "http://localhost:8765"
# keep any real study key and logs out of the way while testing
for f in ("study-key.json", "logs"):
    if os.path.exists(f):
        shutil.move(f, f + ".real")
srv = subprocess.Popen([sys.executable, "server.py", "checkpoint_grpo2.pt", "8765", "4", "full", "long", "exact", "fitkey", "retry", "kick", "steady4", "dry1", "pitch", "batch", "secs3"], stdout=open("e2e_server.txt", "w"), stderr=subprocess.STDOUT)


def call(path, body=None):
    req = urllib.request.Request(U + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())


for i in range(120):
    try:
        call("/poll")
        break
    except Exception:
        time.sleep(5)

for system in ("A", "B"):
    print(system, call("/start", {"code": "e2etest", "system": system}), flush=True)
    start, behind, notes, pressed = time.time(), 0.0, 0, False
    last = time.time()
    while time.time() - start < 60:
        play = time.time() - start
        r = call(f"/poll?play={play:.2f}&since={notes}")
        notes += len(r["notes"])
        # music is behind if the server hasn't made it up to where playback is
        if r["ready"] < play:
            behind += time.time() - last
        last = time.time()
        if play > 15 and not pressed:
            m = call("/motifs")[0]
            print("press", call("/press", {"motif": m, "t": play, "slot": 0, "how": "menu"}), flush=True)
            pressed = True
        time.sleep(0.25)
    print(system, "end", call("/end", {"stalled": behind}), f"notes {notes}, behind playback {behind:.1f}s of 60", flush=True)
    while call("/poll")["on"]:
        time.sleep(1)

print("logs:", sorted(os.listdir("logs")), flush=True)
print("key:", json.load(open("study-key.json")), flush=True)
srv.kill()
shutil.rmtree("logs")
os.remove("study-key.json")
for f in ("study-key.json", "logs"):
    if os.path.exists(f + ".real"):
        shutil.move(f + ".real", f)
