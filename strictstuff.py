import json
import sys


TOL = 0.3
KEEP = 0.6
NEAR = 3


def strict(notes, m, transpose=False, tol=TOL):
    on = sorted((n[0], n[2]) for n in notes)
    gaps = [b[0] - a[0] for a, b in zip(m, m[1:])]
    best = 0

    for t0, p0 in on:
        shift = p0 - m[0][2] if transpose else 0
        if not transpose and p0 != m[0][2]:
            continue

        hit, last, owed = 1, t0, 0.0
        for k, g in enumerate(gaps):
            owed += g
            want = last + owed
            slack = max(0.08, tol * owed)
            found = [t for t, p in on if p == m[k + 1][2] + shift and abs(t - want) <= slack]

            if found:
                hit += 1
                last = min(found, key=lambda t: abs(t - want))
                owed = 0.0

        best = max(best, hit / len(m))

    return best


def loose(notes, m):
    on = sorted((n[0], n[2]) for n in notes)
    gaps = [b[0] - a[0] for a, b in zip(m, m[1:])]
    sign = lambda x: (x > 0) - (x < 0)
    best = (0, 0)

    for t0, p0 in on:
        shift = p0 - m[0][2]
        hit, same, last, prev, lastk, owed = 1, 1, t0, p0, 0, 0.0
        for k, g in enumerate(gaps):
            owed += g
            want = last + owed
            slack = max(0.08, TOL * owed)
            want_p = m[k + 1][2] + shift
            found = [(t, p) for t, p in on if abs(t - want) <= slack and abs(p - want_p) <= NEAR
                     and sign(p - prev) == sign(m[k + 1][2] - m[lastk][2])]

            if found:
                t, p = min(found, key=lambda x: (abs(x[1] - want_p), abs(x[0] - want)))
                hit += 1
                same += p == want_p
                last, prev, lastk = t, p, k + 1
                owed = 0.0

        best = max(best, (hit / len(m), same / len(m)))

    return best


def find_runs(notes, m, transpose=False, octaves=False, tol=TOL, keep=KEEP):
    order = sorted(range(len(notes)), key=lambda i: notes[i][0])
    gaps = [b[0] - a[0] for a, b in zip(m, m[1:])]
    runs = []

    for i0 in order:
        shift = notes[i0][2] - m[0][2] if transpose else 0
        if not transpose and shift != 0:
            continue
        if octaves and shift % 12:
            continue

        run, last, owed = [i0], notes[i0][0], 0.0
        for k, g in enumerate(gaps):
            owed += g
            want = last + owed
            slack = max(0.08, tol * owed)
            found = [i for i in order if notes[i][2] == m[k + 1][2] + shift and abs(notes[i][0] - want) <= slack]

            if found:
                best = min(found, key=lambda i: abs(notes[i][0] - want))
                run.append(best)
                last = notes[best][0]
                owed = 0.0

        if len(run) >= keep * len(m):
            runs.append(run)

    used, keep = set(), []
    for run in sorted(runs, key=len, reverse=True):
        if not used & set(run):
            keep.append(run)
            used |= set(run)
    return keep


def b_section(v):
    chunks = v["chunks"]
    ends = [c["start"] for c in chunks[1:]] + [1e9]
    spans = [(c["start"], e) for c, e in zip(chunks, ends) if c["label"] == "B"]
    return (spans[0][0], spans[-1][1]) if spans else None


if __name__ == "__main__":
    data = json.load(open(sys.argv[1]))
    rows = {"B on": [], "same spot, A A A": [], "same spot, no motif": []}
    whole = 0

    for w in data:
        vs = {v["name"]: v for v in w["versions"]}
        span = b_section(vs["A B A cut"])
        if span is None:
            continue

        for row, name in [("B on", "A B A cut"), ("same spot, A A A", "A A A"), ("same spot, no motif", "no motif")]:
            notes = [n for n in vs[name]["notes"] if span[0] <= n[0] < span[1]]
            rows[row].append((strict(notes, w["b"]), strict(notes, w["b"], True)))

        whole += rows["B on"][-1][0] == 1.0

    print(f"motif length {len(data[0]['b'])}, {len(rows['B on'])} pieces")
    print("                      exact pitch  any key")
    for row, vals in rows.items():
        print(f"{row:22s} {sum(v[0] for v in vals) / len(vals):.2f}         {sum(v[1] for v in vals) / len(vals):.2f}")

    print(f"B came out whole and exact in {whole} of {len(rows['B on'])} pieces")
