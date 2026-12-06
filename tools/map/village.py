r"""The starting village's detailed map (Maps\StartingVillage.png, 53 x 73 blocks,
north up) read per block, for upscale_master.py to stamp into the block-scale master."""
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
BLOCKS = (53, 73)                       # the map's size in blocks (World Plan 0.1)
# the map's colour classes (its own palette)
GRASS, CLIFF, RIVER, ROAD, STONE, TREE, OTHER = range(7)
PROTO = [((192, 248, 200), GRASS), ((160, 184, 160), CLIFF),
         ((48, 104, 152), RIVER), ((56, 136, 168), RIVER), ((96, 160, 208), RIVER), ((128, 184, 224), RIVER),
         ((168, 208, 248), RIVER),
         ((184, 168, 144), ROAD), ((176, 160, 136), ROAD),
         ((200, 200, 200), STONE), ((136, 136, 136), STONE),
         ((32, 144, 48), TREE), ((24, 80, 24), TREE), ((16, 112, 40), TREE), ((40, 176, 80), TREE),
         ((32, 32, 32), OTHER), ((0, 0, 0), OTHER), ((120, 88, 8), OTHER), ((72, 40, 0), OTHER),
         ((248, 248, 248), OTHER), ((72, 88, 72), OTHER), ((104, 96, 80), OTHER)]


def read_village(path, samples=9):
    """Per block (73 rows x 53 columns): its class (the most common among a grid of
    samples inside it), the share of river samples, and its most common colour."""
    a = np.asarray(Image.open(path).convert('RGB')).astype(np.int32)
    H, W = a.shape[:2]; bw, bh = BLOCKS
    sx, sy = W / bw, H / bh
    off = (np.arange(samples) + 0.5) / samples
    xs = np.clip(((np.arange(bw)[:, None] + off[None, :]) * sx).astype(int), 0, W - 1)   # bw x s
    ys = np.clip(((np.arange(bh)[:, None] + off[None, :]) * sy).astype(int), 0, H - 1)
    px = a[ys[:, None, :, None], xs[None, :, None, :]]           # bh x bw x s x s x 3
    pr = np.array([p for p, _ in PROTO], np.int32); pc = np.array([c for _, c in PROTO])
    d = ((px[..., None, :] - pr) ** 2).sum(-1)
    cls = pc[np.argmin(d, -1)].reshape(bh, bw, -1)
    counts = np.stack([(cls == k).sum(-1) for k in range(7)], -1)
    block = np.argmax(counts, -1)
    river = counts[..., RIVER] / cls.shape[-1]
    q = (px.reshape(bh, bw, -1, 3) // 8 * 8)
    key = (q[..., 0] << 16) | (q[..., 1] << 8) | q[..., 2]
    colour = np.zeros((bh, bw, 3), np.uint8)
    for y in range(bh):
        for x in range(bw):
            u, c = np.unique(key[y, x], return_counts=True); k = u[np.argmax(c)]
            colour[y, x] = (k >> 16 & 255, k >> 8 & 255, k & 255)
    return block, river, colour
