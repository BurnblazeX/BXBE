"""BXSS against native: dev_level on Tier C at a small scale with BXSS, beside
the same views drawn at the full size without it (--tier b, a: pass --extra
"async_rays 0", so the light is as far along in every run).

    python tools/bxss_test.py [--exe build/windows/Release/bxbe.exe] [--bxss performance] [--size 1280x720] [--out DIR]

Four headless runs of the same views (the spawn view, up close, the church
with its torches and Bob's lit, each at turns 0-3): native; the small scale
shown as it is (bxss off); BXSS; and BXSS's view of how it rebuilt each pixel.
Prints, per view, the share of the block faces' pixels past PIXEL from native
(0-255, the worst channel) with BXSS and without it, and how the picture was
rebuilt. Passes when every view's BXSS share and their mean are under LIMITS, and native drawn through BXSS (bxaa, full size) is the same
picture. Exit 0 passed, 1 a view is past it, 2 a run failed.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCALES = {"ultra_quality": 0.75, "quality": 0.67, "balanced": 0.58, "performance": 0.5, "ultra_performance": 0.33}
PIXEL = 24
# The share of the block faces' pixels at most (a view; over the views), and of the picture's the full size may differ
# by. Tiers B and A: their rays are turned per pixel of the small draw, so two runs aren't the same picture.
LIMITS = {"c": (0.01, 0.005, 0.0005), "b": (0.02, 0.01, 0.01), "a": (0.02, 0.01, 0.01)}
SETUP = ["time 15", "daycycle 0", "autoexposure 0", "exposure 0", "wind 0 0", "npcs 0", "timescale 0",
         "torch 8 36", "torch 12 36", "torch 8 40", "torch 12 40", "torch hold 1"]
VIEWS = [("spawn", ["cam zoom 0"]), ("close", ["cam zoom 1"]), ("church", ["cam zoom 0", "cam at 10 38 0"])]
SETTLE, STEP = 90, 60


TIER = "c"


def run(exe, size, out, lines):
    os.makedirs(out, exist_ok=True)
    names, cmd, at = [], ["+" + l for l in SETUP + lines], 3
    for view, frame in VIEWS:
        cmd += [f"+after {at} cam turn 0"] + [f"+after {at} {l}" for l in frame]
        at += SETTLE
        for turn in range(4):
            if turn:
                cmd.append(f"+after {at} cam turn {turn}")
                at += STEP
            names.append(f"{view}_{turn}")
            cmd.append(f"+after {at} screenshot {os.path.join(out, names[-1] + '.png')}")
            at += 2
    store = tempfile.mkdtemp(prefix="bxss_test_")
    p = subprocess.run([exe, "--headless", "--tier", TIER, "--size", size, "--frames", str(at + 4), "--store", store] + cmd,
                       capture_output=True, text=True, errors="replace", timeout=1200)
    missing = [n for n in names if not os.path.exists(os.path.join(out, n + ".png"))]
    if p.returncode or missing:
        print(f"FAILED ({' '.join(lines)}): exit {p.returncode}, missing {missing}\n{(p.stdout + p.stderr)[-800:]}")
        sys.exit(2)
    return names


def load(out, name):
    return np.asarray(Image.open(os.path.join(out, name + ".png")).convert("RGB"), dtype=np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(ROOT, "build", "windows", "Release", "bxbe.exe"))
    ap.add_argument("--bxss", default="performance", choices=list(SCALES))
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--tier", default="c")
    ap.add_argument("--extra", action="append", default=[], help="a line for every run")
    ap.add_argument("--with", dest="with_", action="append", default=[], help="a line for the BXSS runs (bxss_temporal 1)")
    ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "bxss_test"))
    a = ap.parse_args()
    global TIER
    TIER = a.tier
    SETUP.extend(a.extra)
    sharp = ["bxss_smooth 0", "bxss_edges off"]  # against native, which has no smoothing
    exe, out = os.path.abspath(a.exe), os.path.abspath(a.out)
    d = {k: os.path.join(out, k) for k in ("native", "same", "small", "bxss", "view")}
    names = run(exe, a.size, d["native"], ["bxss off", "render_scale 1"])
    run(exe, a.size, d["same"], ["bxss bxaa"] + sharp)
    run(exe, a.size, d["small"], ["bxss off", f"render_scale {SCALES[a.bxss]}"])
    run(exe, a.size, d["bxss"], [f"bxss {a.bxss}"] + sharp + a.with_)
    run(exe, a.size, d["view"], [f"bxss {a.bxss}", "bxss_view 1"] + sharp + a.with_)
    print(f"tier {a.tier}, {a.bxss} ({SCALES[a.bxss]}) at {a.size}: pixels past {PIXEL} from native, of the block faces'")
    failed, with_, without = False, [], []
    share, most, same = LIMITS[a.tier]
    for n in names:
        native, v = load(d["native"], n), load(d["view"], n)
        off = {k: np.abs(load(d[k], n) - native).max(axis=2) for k in ("same", "small", "bxss")}
        r, g, b = v[..., 0], v[..., 1], v[..., 2]
        how = np.where((r > 2 * g) & (b > 2 * g), 4, np.where((b > r) & (b > g), 3, np.where((r > g * 2), 2, np.where(r > g, 1, 0))))  # bxss.slang kHow
        face = (how < 2) | (how == 4)
        s = {k: float((x[face] > PIXEL).mean()) for k, x in off.items()}
        with_.append(s["bxss"])
        without.append(s["small"])
        bad = s["bxss"] > share or float((off["same"] > 2).mean()) > same
        failed |= bad
        print(f"  {n:9} bxss {100 * s['bxss']:5.2f}%  nearest {100 * s['small']:5.2f}%   exact {100 * (how == 0).mean():4.1f}% "
              f"borrowed {100 * (how == 1).mean():4.1f}% kept {100 * (how == 4).mean():4.1f}% nothing {100 * (how == 2).mean():5.2f}% other {100 * (how == 3).mean():4.1f}%   "
              f"full size {100 * (off['same'] > 2).mean():.3f}%{'   PAST IT' if bad else ''}")
        Image.fromarray(np.clip(off["bxss"] * 4, 0, 255).astype(np.uint8)).save(os.path.join(out, n + "_diff.png"))
    mean = float(np.mean(with_))
    print(f"  mean      bxss {100 * mean:5.2f}%  nearest {100 * float(np.mean(without)):5.2f}%")
    return 1 if failed or mean > most else 0


if __name__ == "__main__":
    sys.exit(main())
