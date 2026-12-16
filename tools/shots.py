"""The picture check: headless shots of fixed views, each tier and every camera
turn, compared with the kept ones in tests/shots/ within a tolerance.

    python tools/shots.py [--exe build/windows/Release/bxbe.exe] [--tiers c,b,a] [--update] [--out DIR] [--extra LINE]

Each tier is one headless run on dev_level at a fixed hour, exposure and size:
the spawn view and the church inside (`cam at 10 38 0`), each at turns 0-3.
A shot passes when its mean difference from the kept one is under MEAN
(0-255 a channel) and under SHARE of its pixels differ by more than PIXEL.
The GPU's caches (the texel table's inserts, GI's slices) aren't bit for bit
the same run to run, so the bar is what an eye would see, not exact bits.
--update writes the shots as the kept ones (after a change that's meant to
show: look at them first). A tier the device can't run (Tier A without ray
queries) is skipped. Exit 0 all passed, 1 a shot differs, 2 a run failed.
Failures leave the shot and a diff image (x4) in --out.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEPT = os.path.join(ROOT, "tests", "shots")
SIZE = "640x360"
MEAN = 2.0    # mean abs difference, 0-255 a channel (run to run: under 1)
PIXEL = 40    # a pixel differs past this on any channel
SHARE = 0.01  # at most this share of pixels may

SETUP = ["time 15", "daycycle 0", "autoexposure 0", "exposure 0", "wind 0 0", "npcs 0"]
# (name, the line that frames it); every view is shot at turns 0-3.
VIEWS = [("spawn", None), ("church", "cam at 10 38 0")]
SETTLE = 60  # frames before the first shot of a view (its texels' histories fill, the roof's gone; a light job can span 8 of these short frames)
STEP = 24    # frames after each turn


def plan(out, extra=()):
    """The `+` lines of one run, its shots' names and its frame count."""
    lines, names, at = [f"+{l}" for l in list(SETUP) + list(extra)], [], 1
    for view, frame in VIEWS:
        if frame:
            lines.append(f"+after {at} {frame}")
        at += SETTLE
        for turn in range(4):
            if turn:
                lines.append(f"+after {at} cam turn {turn}")  # quarters, absolute
                at += STEP
            name = f"{view}_{turn}"
            lines.append(f"+after {at} screenshot {os.path.join(out, name + '.png')}")
            names.append(name)
            at += 2
        lines.append(f"+after {at} cam turn 0")
        at += 2
    return lines, names, at + 4


def run(exe, tier, out, extra=()):
    os.makedirs(out, exist_ok=True)
    store = tempfile.mkdtemp(prefix="bxbe_shots_")
    lines, names, frames = plan(out, extra)
    cmd = [exe, "--headless", "--tier", tier, "--size", SIZE, "--frames", str(frames), "--store", store] + lines
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=1800)
    log = p.stdout + p.stderr
    if p.returncode != 0:
        return None, f"exit {p.returncode}" + (" (validation errors)" if p.returncode == 3 else "")
    ran = re.search(r"running on .*, Tier (\w)", log)
    if ran and ran.group(1).lower() != tier:
        return None, f"skipped: the device runs Tier {ran.group(1)}"
    missing = [n for n in names if not os.path.exists(os.path.join(out, n + ".png"))]
    if missing:
        return None, "no shot " + ", ".join(missing)
    return names, log


def compare(shot, kept):
    a = np.asarray(Image.open(shot).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(kept).convert("RGB"), dtype=np.int16)
    if a.shape != b.shape:
        return False, f"size {a.shape[1]}x{a.shape[0]}, kept {b.shape[1]}x{b.shape[0]}", None
    d = np.abs(a - b)
    mean = float(d.mean())
    share = float((d.max(axis=2) > PIXEL).mean())
    ok = mean <= MEAN and share <= SHARE
    return ok, f"mean {mean:.2f}, {share * 100:.2f}% of pixels past {PIXEL}", d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(ROOT, "build", "windows", "Release", "bxbe.exe"))
    ap.add_argument("--tiers", default="c,b,a")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--extra", action="append", default=[], help="a console line run first (to try the check: `--extra 'gi 0'`)")
    ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "bxbe_shots"))
    args = ap.parse_args()
    failed = broken = 0
    for tier in args.tiers.split(","):
        out = os.path.join(args.out, tier)
        names, log = run(args.exe, tier, out, args.extra)
        if names is None:
            if log.startswith("skipped"):
                print(f"tier {tier}: {log}")
                continue
            print(f"tier {tier}: FAILED, {log}")
            broken += 1
            continue
        kept = os.path.join(KEPT, tier)
        for n in names:
            shot, k = os.path.join(out, n + ".png"), os.path.join(kept, n + ".png")
            if args.update:
                os.makedirs(kept, exist_ok=True)
                Image.open(shot).save(k, optimize=True)
                print(f"tier {tier} {n}: kept")
                continue
            if not os.path.exists(k):
                print(f"tier {tier} {n}: no kept shot (run with --update)")
                failed += 1
                continue
            ok, why, d = compare(shot, k)
            print(f"tier {tier} {n}: {'ok' if ok else 'DIFFERS'}, {why}")
            if not ok:
                failed += 1
                if d is not None:
                    Image.fromarray(np.clip(d * 4, 0, 255).astype(np.uint8)).save(os.path.join(out, n + "_diff.png"))
    if broken:
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
