"""Finds the GPU spikes in a Tracy trace and the zones that make them.

    python tools/gpu_spikes.py <trace.tracy> [--pass terrain] [--factor 1.3] [--top 12]

Exports the trace's GPU zones (tracy-csvexport -g, from vcpkg's tracy tools),
groups them into frames by the pass zone (`terrain` by default: the frame
graph times each pass, GPU_ZONE the steps inside), then prints each zone's
median and worst, the frames over factor x the pass's median with the zones
that grew most in them, and how far apart those frames are.
"""
import argparse
import csv
import glob
import io
import os
import statistics
import subprocess
import sys


def find_export():
    here = os.path.dirname(os.path.abspath(__file__))
    hits = glob.glob(os.path.join(here, "..", "build", "*", "vcpkg_installed", "*", "tools", "tracy", "tracy-csvexport*"))
    if not hits:
        sys.exit("tracy-csvexport not found under build/*/vcpkg_installed (vcpkg's tracy[cli-tools])")
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--pass", dest="pass_name", default="terrain")
    ap.add_argument("--factor", type=float, default=1.3)
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    out = subprocess.run([find_export(), "-g", a.trace], capture_output=True, text=True, check=True).stdout
    rows = [(r["name"], int(r["Time from start of program"]), int(r["GPU execution time"])) for r in csv.DictReader(io.StringIO(out))]
    rows.sort(key=lambda r: r[1])
    # Frames: each pass zone and the zones that start within it.
    frames = []
    passes = [r for r in rows if r[0] == a.pass_name]
    if not passes:
        sys.exit(f"no '{a.pass_name}' zones in the trace")
    j = 0
    for name, start, dur in passes:
        zones = {}
        while j < len(rows) and rows[j][1] < start:
            j += 1
        k = j
        while k < len(rows) and rows[k][1] < start + dur:
            n, _, d = rows[k]
            if n != a.pass_name:
                zones[n] = zones.get(n, 0) + d
            k += 1
        frames.append((start, dur, zones))
    ms = lambda ns: ns / 1e6
    total = [f[1] for f in frames]
    med = statistics.median(total)
    names = sorted({n for f in frames for n in f[2]})
    medians = {n: statistics.median([f[2].get(n, 0) for f in frames]) for n in names}
    span = ms(frames[-1][0] - frames[0][0]) / 1000
    print(f"{len(frames)} frames over {span:.1f} s; {a.pass_name}: median {ms(med):.2f} ms, "
          f"p99 {ms(sorted(total)[int(len(total) * 0.99)]):.2f}, max {ms(max(total)):.2f}")
    print(f"{'zone':28} {'median':>7} {'p99':>7} {'max':>7}")
    for n in sorted(names, key=lambda n: -medians[n]):
        v = sorted(f[2].get(n, 0) for f in frames)
        print(f"{n:28} {ms(medians[n]):7.3f} {ms(v[int(len(v) * 0.99)]):7.3f} {ms(v[-1]):7.3f}")
    spikes = [f for f in frames if f[1] > a.factor * med]
    print(f"\n{len(spikes)} frames over {a.factor} x the median:")
    t0 = frames[0][0]
    for start, dur, zones in spikes[: a.top]:
        grew = sorted(((zones.get(n, 0) - medians[n], n) for n in names), reverse=True)[:3]
        what = ", ".join(f"{n} +{ms(g):.2f}" for g, n in grew if g > 0)
        print(f"  {ms(start - t0) / 1000:7.3f} s  {ms(dur):6.2f} ms  {what}")
    if len(spikes) > 1:
        gaps = [ms(spikes[i + 1][0] - spikes[i][0]) for i in range(len(spikes) - 1)]
        print(f"gaps between them (ms): median {statistics.median(gaps):.0f}, " +
              " ".join(f"{g:.0f}" for g in gaps[: a.top * 2]))


if __name__ == "__main__":
    main()
