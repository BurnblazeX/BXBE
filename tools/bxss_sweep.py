"""How pixel-bound a tier is: the GPU's time at each render scale, 1440p, in
dev_level's spawn view, up close and in the church, its torches and Bob's lit,
standing still and walking.

    python tools/bxss_sweep.py --exe bxbe.exe --tiers c,b,b:low,a [--scales 1,0.5] [--extra "bxss custom"] [--rounds 4]

One run a view, stepping through the scales, each held past `perf stats`' 3 s.
A run starts once no other headless bxbe is on the GPU; the best of --rounds
runs is shown, since what else the GPU does only adds. Then a fit over the
scales of ms = fixed + pixels x k: the share of the native frame that goes
with the pixels.
"""
import argparse
import os
import re
import subprocess
import tempfile
import time

import numpy as np

# Frames that last 3 s and a bit at the scale, on the dev box (RTX 5060 Ti).
FRAMES = {"c": lambda s: int(6500 + 13000 * (1 - s)), "b": lambda s: int(1700 + 1800 * (1 - s)), "a": lambda s: int(1400 + 1200 * (1 - s))}
WARM = 400
TORCHES = ["torch 8 36", "torch 12 36", "torch 8 40", "torch 12 40"]


def walk(a, b, end, step=120):
    return [f"after {f} hold {a if k % 2 == 0 else b} {step}" for k, f in enumerate(range(60, end, step))]


SCENES = {
    "spawn stand": lambda end: [],
    "spawn walk": lambda end: walk("s", "w", end),
    "close stand": lambda end: ["cam zoom 1", "after 5 cam turn 2"],
    "close walk": lambda end: ["cam zoom 1", "after 5 cam turn 2"] + walk("w", "s", end),
    "church stand": lambda end: TORCHES + ["after 3 cam at 10 38 0"],
    "church walk": lambda end: TORCHES + ["after 3 cam at 10 38 0"] + walk("w", "s", end),
}


def headless():
    """The headless bxbe runs going (a game open in a window isn't waited for: it adds to every number alike)."""
    q = "Get-CimInstance Win32_Process -Filter \"Name='bxbe.exe'\" | ? { $_.CommandLine -like '*--headless*' } | % { $_.ProcessId }"
    out = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True).stdout
    return {int(p) for p in out.split()}


def wait_clear(quiet=4):
    since = time.time()
    while time.time() - since < quiet:
        if headless():
            since = time.time()
        time.sleep(0.5)


def run(exe, tier, quality, scales, scene, extra):
    """(fps, gpu ms) a scale."""
    store = os.path.join(tempfile.gettempdir(), f"bxss_sweep_{tier}_{quality}")
    os.makedirs(store, exist_ok=True)
    cfg = os.path.join(store, "config.cfg")
    if os.path.exists(cfg):
        os.remove(cfg)
    at, steps = WARM, []
    for s in scales:
        steps.append(f"after {at} render_scale {s}")
        at += FRAMES[tier](s)
        steps.append(f"after {at} perf stats")
        at += 2
    lines = ["vsync 0", "shader_watch 0", "asset_watch 0", "autoexposure 0", "exposure 0", "time 15", "daycycle 0", "npcs 0",
             "texel_quality " + quality, "torch hold 1"] + extra + SCENES[scene](at) + steps
    wait_clear()
    p = subprocess.run([exe, "--headless", "--size", "2560x1440", "--frames", str(at + 2), "--tier", tier, "--store", store]
                       + ["+" + l for l in lines], capture_output=True, text=True, errors="replace")
    got = [(int(m[1]), float(m[2])) for m in re.finditer(r"^(\d+) fps.*?gpu ([\d.]+)", p.stdout, re.M)]
    if p.returncode or len(got) != len(scales):
        print("FAILED", tier, quality, scene, p.returncode, (p.stdout + p.stderr)[-500:], flush=True)
        return [None] * len(scales)
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--tiers", default="c,b,b:low,a")
    ap.add_argument("--scales", default="1,0.75,0.67,0.58,0.5,0.33")
    ap.add_argument("--scenes", default="")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--extra", action="append", default=[])
    a = ap.parse_args()
    scales = [float(s) for s in a.scales.split(",")]
    for t in a.tiers.split(","):
        tier, _, quality = t.partition(":")
        quality = quality or "high"
        print(f"tier {t}: GPU ms at " + ", ".join(f"{s:g}" for s in scales), flush=True)
        shares = []
        for scene in SCENES:
            if a.scenes and not any(s in scene for s in a.scenes.split(",")):
                continue
            best = [None] * len(scales)
            for _ in range(a.rounds):
                for i, r in enumerate(run(os.path.abspath(a.exe), tier, quality, scales, scene, a.extra)):
                    if r and (best[i] is None or r[1] < best[i][1]):
                        best[i] = r
            text = f"  {scene:13}" + "".join(f"{b[1]:7.2f}" if b else "      -" for b in best)
            text += "   fps " + " ".join(str(b[0]) if b else "-" for b in best)
            if len(scales) > 2 and all(best):
                k, fixed = np.polyfit([s * s for s in scales], [b[1] for b in best], 1)
                shares.append(k / (k + fixed))
                text += f"   pixels {100 * shares[-1]:.0f}%"
            print(text, flush=True)
        if shares:
            print(f"  mean pixel share {100 * sum(shares) / len(shares):.0f}%", flush=True)


if __name__ == "__main__":
    main()
