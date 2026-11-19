"""The world scale test (plan §3.2): headless runs across block sizes, Grids
and texel densities, checked for validation errors and sane output.

    python tools/scale_test.py [--exe build/windows/Release/bxbe.exe] [--out DIR] [scale ...]

Each run builds the same small scene with console commands (a floor, a
pillar, a slab, a chair, a tree, a torch, a smoke cloud), at block columns, so
it means the same at every scale, and takes a screenshot. A run passes when
the game exits 0 (3 is validation errors), logs no errors, and its picture
isn't one flat colour. A scale is block/grid/art (world/scale.h).
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile
import zlib

SCALES = ["1.5/3/24", "1/3/24", "0.5/3/24", "1.5/1/24", "1/1/16", "0.5/1/64", "1/1/64", "1/2/16", "1.5/4/24", "1.5/6/24"]

SCENE = [
    "fill -12 -1 -12 12 8 12 air",
    "fill -8 0 -8 8 0 8 grass",
    "fill 2 1 2 2 3 2 stoneBricks",
    "fill -2 1 2 -2 1 2 stoneBricks slab",
    "fill 4 1 -1 4 1 -1 stoneBricks slope",
    "fill 4 1 2 4 1 2 stoneBricks steps",
    "model place decor_chair 1 -1",
    "tree 0 -4 120 7",
    "torch -3 1",
    "smoke cast -4 -2",
    "time 15",
    "daycycle 0",
]


def png_colours(path):
    """How many distinct pixels a PNG has (8-bit RGB or RGBA, any filter)."""
    data = open(path, "rb").read()
    i, idat, w, h, ct = 8, b"", 0, 0, 0
    while i < len(data):
        n = struct.unpack(">I", data[i:i + 4])[0]
        t, c = data[i + 4:i + 8], data[i + 8:i + 8 + n]
        if t == b"IHDR":
            w, h = struct.unpack(">II", c[:8])
            ct = c[9]
        elif t == b"IDAT":
            idat += c
        i += 12 + n
    bpp = 4 if ct == 6 else 3
    raw = zlib.decompress(idat)
    stride = w * bpp
    prev = bytearray(stride)
    seen = set()
    for y in range(h):
        f = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for x in range(stride):
            a = line[x - bpp] if x >= bpp else 0
            b = prev[x]
            c = prev[x - bpp] if x >= bpp else 0
            if f == 1:
                line[x] = (line[x] + a) & 255
            elif f == 2:
                line[x] = (line[x] + b) & 255
            elif f == 3:
                line[x] = (line[x] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        prev = line
        for x in range(0, stride, bpp * 7):  # a sample is enough
            seen.add(bytes(line[x:x + 3]))
    return len(seen)


def run(exe, scale, out):
    name = scale.replace("/", "_").replace(".", "p")
    store = os.path.join(out, "store_" + name)
    shot = os.path.join(out, name + ".png")
    lines = ["+" + c for c in SCENE] + ["+after 2 cam at 0 0", "+after 40 screenshot " + shot]
    args = [exe, "--headless", "--size", "640x360", "--frames", "50", "--store", store, "--scale", scale] + lines
    p = subprocess.run(args, capture_output=True, text=True, errors="replace")
    log = p.stdout + p.stderr
    errors = [l for l in log.splitlines() if "[error]" in l.lower() or "error:" in l.lower()]
    problems = []
    if p.returncode != 0:
        problems.append("exit {}{}".format(p.returncode, " (validation errors)" if p.returncode == 3 else ""))
    problems += errors[:5]
    if not os.path.exists(shot):
        problems.append("no screenshot")
    elif png_colours(shot) < 8:
        problems.append("the picture is one flat colour")
    return problems, shot


def main():
    ap = argparse.ArgumentParser()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--exe", default=os.path.join(root, "build", "windows", "Release", "bxbe.exe"))
    ap.add_argument("--out", default=None)
    ap.add_argument("scales", nargs="*", default=SCALES)
    a = ap.parse_args()
    a.exe = os.path.abspath(a.exe)
    out = a.out or tempfile.mkdtemp(prefix="bxbe_scale_")
    os.makedirs(out, exist_ok=True)
    failed = 0
    for scale in a.scales:
        problems, shot = run(a.exe, scale, out)
        failed += bool(problems)
        print("{:10} {}".format(scale, "ok  " + shot if not problems else "FAIL"))
        for pr in problems:
            print("    " + pr)
    print("{} of {} scales pass".format(len(a.scales) - failed, len(a.scales)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
