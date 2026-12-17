"""BXSS in motion against native, frame for frame: headless, a frame is one tick, so a walk or a turn is the
same in every run.

    python tools/bxss_motion.py --exe bxbe.exe --out DIR [--size 2560x1440] [--bxss performance] [--scale 0.5]

Walks (spawn, close, church; Bob's torch lit, the church's too) and turns through all four quarters, PAIRS
pairs of frames each, drawn natively, small as it is, and with BXSS. Prints for each the mean share of pixels past 24
from native, the worst frame's, and the flicker: the share of pixels whose change since the frame before is
more than 24 off native's change (what crawls or shimmers that shouldn't).
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

PAIRS, EVERY = 12, 5  # a screenshot takes a few frames to come back: one every 5, and a second run a frame on
BASE = ["time 15", "daycycle 0", "autoexposure 0", "exposure 0", "wind 0 0", "npcs 0", "torch hold 1",
        "torch 8 36", "torch 12 36", "torch 8 40", "torch 12 40"]
PLACES = {"spawn": ["cam zoom 0"], "close": ["cam zoom 1"], "church": ["after 3 cam at 10 38 0"]}
MOVES = {"walk": ["after 100 hold w 80"], "turn": ["after 104 cam ease 1", "after 119 cam ease 2", "after 134 cam ease 3", "after 149 cam ease 4"]}

TIER = "c"


def shoot(exe, size, out, setup, place, move):
    """PAIRS of (a frame, the next one)."""
    os.makedirs(out, exist_ok=True)
    got = []
    for k in (0, 1):
        files = [os.path.join(out, f"{place}_{move}_{i:02}{'ab'[k]}.png") for i in range(PAIRS)]
        cmd = BASE + setup + PLACES[place] + MOVES[move]
        cmd += [f"after {106 + EVERY * i + k} screenshot {f}" for i, f in enumerate(files)]
        p = subprocess.run([exe, "--headless", "--tier", TIER, "--size", size, "--frames", str(116 + EVERY * PAIRS), "--store",
                            tempfile.mkdtemp(prefix="bxss_m_")] + ["+" + c for c in cmd],
                           capture_output=True, text=True, errors="replace", timeout=1200)
        if p.returncode:
            sys.exit(f"FAILED {p.returncode}: {(p.stdout + p.stderr)[-600:]}")
        got.append([np.asarray(Image.open(f).convert("RGB"), dtype=np.int16) for f in files])
    return list(zip(*got))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="2560x1440")
    ap.add_argument("--bxss", default="performance")
    ap.add_argument("--scale", default="0.5")
    ap.add_argument("--only", default="", help="a place, or \"place move\"")
    ap.add_argument("--tier", default="c")
    ap.add_argument("--modes", default="nearest,bxss,bxss_t", help="nearest, bxss, bxss_t (bxss_temporal), native (again: the noise)")
    ap.add_argument("--extra", action="append", default=[], help="a line for every run")
    a = ap.parse_args()
    global TIER
    TIER = a.tier
    sharp = ["bxss " + a.bxss, "bxss_smooth 0", "bxss_edges off"]
    modes = {"native": ["bxss off", "render_scale 1"], "nearest": ["bxss off", "render_scale " + a.scale],
             "bxss": sharp, "bxss_t": sharp + ["bxss_temporal 1"]}
    exe, out = os.path.abspath(a.exe), os.path.abspath(a.out)
    for place in PLACES:
        for move in MOVES:
            if a.only not in f"{place} {move}":
                continue
            n = shoot(exe, a.size, os.path.join(out, "native"), modes["native"] + a.extra, place, move)
            for name in a.modes.split(","):
                f = shoot(exe, a.size, os.path.join(out, name + "_"), modes[name] + a.extra, place, move)
                past = lambda d: float((np.abs(d).max(axis=2) > 24).mean())
                off = [past(x - y) for p, q in zip(f, n) for x, y in zip(p, q)]
                fl = [past((p[1] - p[0]) - (q[1] - q[0])) for p, q in zip(f, n)]
                moved = float(np.mean([past(q[1] - q[0]) for q in n]))
                print(f"{place:7}{move:5} {name:8} off {100 * np.mean(off):5.2f}% (worst {100 * max(off):5.2f}%)  "
                      f"flicker {100 * np.mean(fl):5.2f}%  (native changes {100 * moved:.1f}% a frame)", flush=True)


if __name__ == "__main__":
    main()
