import json
import sys

# strict check for the switching runs: did the motif come out with the same notes and a similar rhythm
# python strictstuff.py <listening-tokens json>

TOL = 0.3  # each gap can be off by this much (or 80 ms)
KEEP = 0.6  # a run counts as the motif if this much of it is there
NEAR = 3  # for loose, how many semitones off a changed note can be


def strict(notes, m, transpose=False, tol=TOL):
    """best share of the motif's notes found in order, exact pitch, each gap within TOL of the motif's gap"""
    on = sorted((n[0], n[2]) for n in notes)
    gaps = [b[0] - a[0] for a, b in zip(m, m[1:])]
    best = 0

    for t0, p0 in on:
        shift = p0 - m[0][2] if transpose else 0
        if not transpose and p0 != m[0][2]:
            continue

        # missed notes are skipped, the next one is expected that much later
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
    """like strict in any key but a note also counts if it goes the same way (up / down) as the motif,
    so a variation with some notes changed (by up to NEAR) still scores. returns (share that goes the right way, share that's exact)"""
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
                # closest to the note the motif would have played
                t, p = min(found, key=lambda x: (abs(x[1] - want_p), abs(x[0] - want)))
                hit += 1
                same += p == want_p
                last, prev, lastk = t, p, k + 1
                owed = 0.0

        best = max(best, (hit / len(m), same / len(m)))

    return best


def find_runs(notes, m, transpose=False, octaves=False, tol=TOL, keep=KEEP):
    """every place the motif shows up (same pitches, similar gaps), as lists of note indexes.
    transpose = in any key, octaves = only whole octaves up or down, tol and keep are for a stricter check"""
    order = sorted(range(len(notes)), key=lambda i: notes[i][0])
    gaps = [b[0] - a[0] for a, b in zip(m, m[1:])]
    runs = []

    for i0 in order:
        shift = notes[i0][2] - m[0][2] if transpose else 0
        if not transpose and shift != 0:
            continue
        if octaves and shift % 12:
            continue

        # same walk as strictstuff, but keep which notes were hit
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

    # longest runs first, and no note gets used twice
    used, keep = set(), []
    for run in sorted(runs, key=len, reverse=True):
        if not used & set(run):
            keep.append(run)
            used |= set(run)
    return keep


def b_section(v):
    # from the first B chunk to the end of the last one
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
