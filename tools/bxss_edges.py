"""BXSS's smoothing against a supersampled picture: dev_level drawn at OVER times the size a side and averaged down.

    python tools/bxss_edges.py --exe bxbe.exe --out DIR [--tier c] [--size 1280x720]

Prints, per mode, the mean difference from it (0-255, the worst channel) over the three views, and over the
pixels on an edge (where native is past 8 from it). bxss_edges one should come nearest: the reference smooths
the texels' edges too.
"""
import argparse
import os

import numpy as np
from PIL import Image

import bxss_test as t

OVER = 4
MODES = {"native": ["bxss off", "render_scale 1"], "bxaa": ["bxss bxaa", "bxss_edges off"], "bxaa half": ["bxss bxaa", "bxss_edges half"],
         "bxaa one": ["bxss bxaa", "bxss_edges one"], "performance": ["bxss performance", "bxss_edges off"],
         "performance one": ["bxss performance", "bxss_edges one"], "performance one T": ["bxss performance", "bxss_edges one", "bxss_temporal 1"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tier", default="c")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--extra", action="append", default=[])
    a = ap.parse_args()
    t.TIER = a.tier
    t.SETUP.extend(a.extra)
    exe, out = os.path.abspath(a.exe), os.path.abspath(a.out)
    w, h = map(int, a.size.split("x"))
    names = t.run(exe, f"{w * OVER}x{h * OVER}", os.path.join(out, "ref"), ["bxss off", "render_scale 1"])
    ref, edge = {}, {}
    for n in names:
        big = np.asarray(Image.open(os.path.join(out, "ref", n + ".png")).convert("RGB"), dtype=np.float32) / 255
        lin = np.where(big <= 0.04045, big / 12.92, ((big + 0.055) / 1.055) ** 2.4)
        m = lin.reshape(h, OVER, w, OVER, 3).mean((1, 3))
        ref[n] = 255 * np.where(m <= 0.0031308, 12.92 * m, 1.055 * m ** (1 / 2.4) - 0.055)
        Image.fromarray(np.round(ref[n]).astype(np.uint8)).save(os.path.join(out, "ref", n + "_down.png"))
    for mode, lines in MODES.items():
        d = os.path.join(out, mode.replace(" ", "_"))
        t.run(exe, a.size, d, lines)
        every, on = [], []
        for n in names:
            x = np.abs(t.load(d, n) - ref[n]).max(axis=2)
            if mode == "native":
                edge[n] = x > 8
            every.append(x.mean())
            on.append(x[edge[n]].mean())
        print(f"{mode:18} all {np.mean(every):5.2f}   on the edges {np.mean(on):5.2f}", flush=True)


if __name__ == "__main__":
    main()
