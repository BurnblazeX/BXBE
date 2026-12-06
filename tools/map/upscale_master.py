"""Upscale the Envearas terrain master from 1 px = 1 chunk (18 m) to block scale.

    python upscale_master.py [--src <master.pdn>] [--out <dir>] [--scale 12]

--scale is pixels per chunk: 12 gives 1 px = 1 block (1.5 m), 18 gives 1 px = 1 m.
Writes into --out (default: a "<scale>x" folder beside the source):
  Envearas Terrain Master <scale>x.pdn   the same 13 layers at the new size
  Biomes (merged).png                    the biome layers flattened, palette colours only
  Height 8-bit.png, Height 16-bit.png    0 = -20 m, 255 (65535) = 340 m
  Preview.png                            a quarter-size look at it, relief shaded

It doesn't just resize. The detail is made up, deterministically (no seed to pass:
the same source gives the same output), after how real land looks at continental
scale (relief, satellite: dendritic ranges, drowned valleys, terrain-following
vegetation), with every distance in true metres (the map is planar, no projection):
  - Height: the painted relief, bicubic on a noise warp, with noise by terrain class,
    is eroded at half the output's resolution by tools/map/erode (stream power along
    a priority-flooded drainage, hillslope diffusion, the large scale held to the
    painting), so ranges get branching ridges and valleys. Hollows left deep become
    tarns; drainage past 0.1 km^2 becomes a creek.
  - Rivers (the Rivers layer's water; line-shaped thin water in the base and paint
    layers: hand-drawn rivers) are traced
    as a network from their mouths and drawn as real channels: sine-generated meanders
    ~11 widths long, loose on gentle grades and nearly straight on steep ones, as wide
    as their catchment or painting makes them (3 m to 80 m), sand bars on the inside of
    bends, a floodplain as wide as the meander belt; the land is graded to their level.
  - Coasts and lake shores lie on the eroded ground's contour of their level within
    two chunks of the painted shore: valleys drown into inlets, ridges stay headlands.
  - Biomes: each pixel takes the class that scores best on how near it was painted,
    its height against that class's local mean (snow lines, foothills on contours),
    and the class's taste for slope, wetness and ridge or valley (forest up valleys,
    rock and snow on crests, fields and wetland on valley floors). Every pixel keeps
    a legend colour. Sand gets dunes across the wind.
  - Relief shading and contours are redrawn from the new height; settlements and
    political are nearest-pixel; the reference layers are smoothed.
"""
import argparse, os, sys, time
from collections import deque
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from pdn import read_pdn, write_pdn_like

Image.MAX_IMAGE_PIXELS = None
CHUNK_M = 18.0
SEA = 14.2                       # 8-bit height of 0 m
STEP_M = 360.0 / 255.0           # metres a height step
DEEP, SHALLOW = 0x071458, 0x212F70
BASE_AMP = {0x071458: 3.0, 0x212F70: 1.5, 0xC4BD99: 0.6, 0x3F7F55: 1.6,
            0x76965C: 5.0, 0x968470: 10.0, 0xBDBFB1: 16.0, 0xA0A8B8: 2.5}
COAST_RGB, LOW_RGB, HIGH_RGB = (20, 20, 20), (60, 90, 50), (70, 45, 30)
L_BASE, L_CLIMATE, L_RIVERS, L_RELIEF, L_CONTOUR, L_HEIGHT = 0, 1, 2, 3, 4, 5
L_REFS, L_PAINT, L_SETTLE, L_POLITICAL = (6, 7, 8), (9, 10), 11, 12
L_WINDS = 8                      # 'Reference - prevailing winds': white arrows
COMPOSITE = (L_BASE, L_CLIMATE, L_RIVERS) + L_PAINT   # the biome layers, bottom first


# ---------------------------------------------------------------- noise (exact, seeded)
def _hash(ix, iy, seed):
    h = (ix.astype(np.uint32) * np.uint32(0x27D4EB2D)) ^ (iy.astype(np.uint32) * np.uint32(0x165667B1))
    h ^= np.uint32(seed * 0x9E3779B9 & 0xFFFFFFFF)
    h ^= h >> np.uint32(15); h *= np.uint32(0x85EBCA6B)
    h ^= h >> np.uint32(13); h *= np.uint32(0xC2B2AE35)
    h ^= h >> np.uint32(16)
    return h.astype(np.float32) * np.float32(2.0 / 4294967295.0) - np.float32(1.0)


def vnoise(x, y, seed):
    """Value noise in [-1, 1], lattice spacing 1, quintic fade."""
    fx, fy = np.floor(x), np.floor(y)
    ix, iy = fx.astype(np.int64), fy.astype(np.int64)
    tx, ty = (x - fx).astype(np.float32), (y - fy).astype(np.float32)
    tx = tx * tx * tx * (tx * (tx * 6 - 15) + 10)
    ty = ty * ty * ty * (ty * (ty * 6 - 15) + 10)
    a, b = _hash(ix, iy, seed), _hash(ix + 1, iy, seed)
    c, d = _hash(ix, iy + 1, seed), _hash(ix + 1, iy + 1, seed)
    ab = a + (b - a) * tx; cd = c + (d - c) * tx
    return ab + (cd - ab) * ty


def fbm(x, y, seed, wavelengths, ridged=False):
    """x, y in metres; octaves at the given wavelengths (metres), gain 0.5; ~[-1, 1]."""
    total = np.zeros(np.shape(x), np.float32); norm = 0.0; amp = 1.0
    for k, lam in enumerate(wavelengths):
        n = vnoise(x / lam + 17.3 * k, y / lam - 9.1 * k, seed + 101 * k)
        if ridged:
            n = 1.0 - 2.0 * np.abs(n)
        total += np.float32(amp) * n; norm += amp; amp *= 0.5
    return total / np.float32(norm)


class Warp:
    """Offsets in chunk units for a point in metres: the borders' shape."""
    OCT = ((72.0, 0.42), (27.0, 0.18), (9.0, 0.07))   # (wavelength m, amplitude chunks)

    def __call__(self, xm, ym):
        du = np.zeros(np.shape(xm), np.float32); dv = np.zeros_like(du)
        for k, (lam, a) in enumerate(self.OCT):
            du += np.float32(a) * vnoise(xm / lam, ym / lam, 11 + k)
            dv += np.float32(a) * vnoise(xm / lam + 31.7, ym / lam - 12.9, 23 + k)
        return du, dv


WARP = Warp()


# ---------------------------------------------------------------- coarse helpers
def rgb_key(layer):
    return (layer[..., 2].astype(np.int32) << 16) | (layer[..., 1].astype(np.int32) << 8) | layer[..., 0]


def shifts8():
    return [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]


def neighbours(a, dy, dx, fill):
    p = np.pad(a, 1, constant_values=fill)
    return p[1 + dy:1 + dy + a.shape[0], 1 + dx:1 + dx + a.shape[1]]


def erode(m, edge=True):
    out = m.copy()
    for dy, dx in shifts8():
        out &= neighbours(m, dy, dx, edge)
    return out


def dilate(m, edge=False):
    out = m.copy()
    for dy, dx in shifts8():
        out |= neighbours(m, dy, dx, edge)
    return out


def components(mask, conn8=True):
    """Labels of mask's connected parts (0 = not in mask), and the count."""
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32); n = 0
    nb = shifts8() if conn8 else [(-1, 0), (1, 0), (0, -1), (0, 1)]
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        n += 1; lab[y0, x0] = n; q = deque([(y0, x0)])
        while q:
            y, x = q.popleft()
            for dy, dx in nb:
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n; q.append((yy, xx))
    return lab, n


def thin(mask):
    """Zhang-Suen thinning: a one-pixel centreline of each line."""
    m = np.pad(mask, 1).astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            P = [m[:-2, 1:-1], m[:-2, 2:], m[1:-1, 2:], m[2:, 2:], m[2:, 1:-1], m[2:, :-2], m[1:-1, :-2], m[:-2, :-2]]
            B = sum(p.astype(np.int32) for p in P)
            A = sum(((P[k] == 0) & (P[(k + 1) % 8] == 1)).astype(np.int32) for k in range(8))
            c = m[1:-1, 1:-1] == 1
            if step == 0:
                c &= (P[0] * P[2] * P[4] == 0) & (P[2] * P[4] * P[6] == 0)
            else:
                c &= (P[0] * P[2] * P[6] == 0) & (P[0] * P[4] * P[6] == 0)
            c &= (B >= 3) & (B <= 6) & (A == 1)   # B >= 3: never eat a line's end or a staircase's corner
            if c.any():
                m[1:-1, 1:-1][c] = 0; changed = True
        if not changed:
            return m[1:-1, 1:-1].astype(bool)


def fill_nearest(lab, keep):
    """lab where keep, else the label of the nearest kept pixel (8-neighbour rings)."""
    out = lab.copy(); have = keep.copy()
    while not have.all():
        grown = False
        for dy, dx in shifts8():
            nb_have = neighbours(have, dy, dx, False)
            take = ~have & nb_have
            if take.any():
                out = np.where(take, neighbours(out, dy, dx, 0), out)
                have = have | take; grown = True
        if not grown:
            break
    return out


def box(a, r):
    """Mean over a (2r+1)^2 square, edges clamped."""
    a = np.pad(a.astype(np.float64), r, mode='edge')
    c = np.cumsum(np.cumsum(a, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    k = 2 * r + 1
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return (s / (k * k)).astype(np.float32)


def fill_from_neighbours(values, hole, mode):
    """Fill hole pixels from non-hole 8-neighbours ('mode' or 'mean'), in passes."""
    v = values.copy(); hole = hole.copy(); h, w = v.shape
    while hole.any():
        ys, xs = np.nonzero(hole); done = []
        for y, x in zip(ys, xs):
            got = [v[y + dy, x + dx] for dy, dx in shifts8()
                   if 0 <= y + dy < h and 0 <= x + dx < w and not hole[y + dy, x + dx]]
            if got:
                if mode == 'mean':
                    done.append((y, x, float(np.mean(got))))
                else:
                    u, c = np.unique(got, return_counts=True); done.append((y, x, u[np.argmax(c)]))
        if not done:
            break
        for y, x, val in done:
            v[y, x] = val; hole[y, x] = False
    return v


# ---------------------------------------------------------------- the coarse model
class Coarse:
    def __init__(self, layers, legend=None):
        self.layers = layers
        h, w = layers[0].shape[:2]; self.h, self.w = h, w
        # composite biome labels: (layer, rgb) of the top opaque biome layer
        self.ids = []; idx = {}
        lab = np.zeros((h, w), np.int32)
        for li in COMPOSITE:
            L = layers[li]; on = L[..., 3] == 255
            if not on.any():
                continue
            key = rgb_key(L)
            for k in np.unique(key[on]):
                if (li, int(k)) not in idx:
                    idx[(li, int(k))] = len(self.ids); self.ids.append((li, int(k)))
                lab[on & (key == k)] = idx[(li, int(k))]
        self.id_layer = np.array([l for l, _ in self.ids]); self.id_rgb = np.array([k for _, k in self.ids])
        is_water = np.isin(self.id_rgb, [DEEP, SHALLOW])
        water = is_water[lab]
        deep = self.id_rgb[lab] == DEEP
        # rivers: what the Rivers layer paints as water, whatever its width (the base
        # layer's water is sea and lakes, thin inlets and straits too); in the paint
        # layer, water lines too thin to hold a 3 x 3 block
        RL = layers[L_RIVERS]
        river = water & (RL[..., 3] == 255) & np.isin(rgb_key(RL), [DEEP, SHALLOW])
        PL = layers[L_PAINT[0]]
        pw_ = (PL[..., 3] == 255) & np.isin(rgb_key(PL), [DEEP, SHALLOW])
        river |= water & pw_ & ~(dilate(erode(pw_, True), False) & pw_)
        # hand-drawn rivers in the base layer: its thin water (no 3 x 3 block) where it's
        # a line (5+ px long, ~2 px thick at most) or carries on a Rivers-layer river;
        # a short notch in a coast stays an inlet
        thin = water & ~(dilate(erode(water, True), False) & water) & ~river
        tl, tn = components(thin)
        for c in range(1, tn + 1):
            m = tl == c; ys_, xs_ = np.nonzero(m)
            ext = max(ys_.max() - ys_.min(), xs_.max() - xs_.min()) + 1
            if (ext >= 5 and len(ys_) <= 2.2 * ext) or (dilate(m) & river).any():
                river |= m
        wide = water & ~river
        # ponds of a few pixels on a river carry it through (they're drawn as ponds too)
        wl, wn = components(wide, conn8=False)
        sizes = np.bincount(wl.ravel(), minlength=wn + 1)
        edge = np.zeros_like(wide); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
        touch = np.zeros(wn + 1, bool); touch[np.unique(wl[deep | edge])] = True
        pond = wide & (sizes[wl] <= 9) & ~touch[wl] & dilate(river)
        pond = np.isin(wl, np.unique(wl[pond])) & (wl > 0)
        # ... and are the river: a knot in a painted line, not a lake (no blob at a junction)
        self.river_painted = river.copy()
        river = river | pond; wide = wide & ~pond; pond = np.zeros_like(pond)
        self.water, self.wide, self.river, self.deep, self.pond = water, wide, river, deep, pond
        self.H = layers[L_HEIGHT][..., 0].astype(np.float32)
        # labels and heights with the rivers taken out (the land either side)
        self.lab = fill_from_neighbours(lab, river, 'mode')
        base = rgb_key(layers[L_BASE])
        u, inv = np.unique(base, return_inverse=True)
        base_ids = np.array([self._id(L_BASE, int(k)) for k in u])[inv.reshape(h, w)]
        self.base_lab = fill_from_neighbours(base_ids, river, 'mode')
        self.Hf = fill_from_neighbours(self.H, river, 'mean').astype(np.float32)
        self.amp = self._amplitude()
        self.wind = self._winds()
        self._surfaces()
        self._river_network()
        self._classes(legend)

    def _classes(self, legend):
        """What the classifier needs per composite id and per coarse pixel."""
        names = {}
        if legend and os.path.exists(legend):
            import json
            for items in json.load(open(legend, encoding='utf-8')).values():
                for it in items:
                    names.setdefault(int(it['hex'][1:], 16), it['name'].lower())
        n = len(self.ids)
        is_w = np.isin(self.id_rgb, [DEEP, SHALLOW])
        water = is_w[self.lab]
        # labels with the water (or the land) filled from the nearest of the other kind
        self.lab_land = fill_nearest(self.lab, ~water | self.river)
        self.lab_water = fill_nearest(self.lab, water & ~self.river)
        self.coastband = dilate(dilate(self.wide)) & dilate(dilate(~self.wide))   # 2 chunks either side
        # each class's local mean height (its painted pixels within ~3 chunks)
        self.M = np.zeros((n, self.h, self.w), np.float32)
        self.P = np.zeros((n, self.h, self.w), np.float32)     # smooth membership, ~3 chunks
        for c in range(n):
            spread = (self.lab_water == c) if is_w[c] else (self.lab_land == c)
            self.P[c] = box(box(spread.astype(np.float32), 2), 1)
            ind = ((self.lab_land == c) & ~water) | ((self.lab_water == c) & water)
            ind = ind.astype(np.float32)
            if ind.sum() == 0:
                self.M[c] = self.Hf.mean(); continue
            wsum = box(box(ind, 3), 3); hsum = box(box(ind * self.Hf, 3), 3)
            glob = float((ind * self.Hf).sum() / ind.sum())
            self.M[c] = np.where(wsum > 0.02, hsum / np.maximum(wsum, 1e-6), glob)
        self.sig_h = 5.0
        # each coarse pixel's candidates: the classes with any painted influence there,
        # most first, so a pixel weighs every class that can reach it (no seams)
        K = 6
        for name, mask in (('cand_land', ~is_w), ('cand_water', is_w)):
            Pm = np.where(mask[:, None, None], self.P, 0)
            order = np.argsort(-Pm, axis=0)[:K]
            top = np.take_along_axis(Pm, order, 0)
            setattr(self, name, np.where(top > 1e-6, order, -1).astype(np.int16))
        # tastes, from the legend's names: (wetness, slope)
        # (wetness, slope, ridge-ness): snow and rock on crests, forest in valleys and
        # ravines, fields and wetland on valley floors, open country on flats and ridges
        self.pw = np.zeros(n, np.float32); self.ps = np.zeros(n, np.float32); self.pt = np.zeros(n, np.float32)
        rules = [(('glacier', 'snowfield'), -0.4, 0.0, 1.5),
                 (('bog', 'swamp', 'wetland', 'mangrove'), 1.0, -0.8, -1.0),
                 (('floodplain', 'farmland', 'oasis'), 0.4, -0.8, -0.5),
                 (('salt flat',), 0.0, -1.0, -0.5),
                 (('crag', 'bare', 'rock', 'reg', 'desert mountains', 'desert hills', 'fell hills'), -0.4, 0.8, 0.8),
                 (('forest', 'taiga', 'woodland', 'cloud', 'conifer', 'jungle'), 0.6, 0.3, -0.6),
                 (('meadow', 'steppe', 'tundra', 'fjell', 'savanna', 'moor', 'heath', 'paramo', 'tussock',
                   'scrub', 'grass', 'hills'), -0.4, -0.3, 0.4)]
        for c, rgb in enumerate(self.id_rgb):
            nm = names.get(int(rgb), '')
            for keys, w_, s_, t_ in rules:
                if any(k in nm for k in keys):
                    self.pw[c], self.ps[c], self.pt[c] = w_, s_, t_; break
        self.pw[is_w] = 0; self.ps[is_w] = 0; self.pt[is_w] = 0
        ang = (np.arange(n) * 2.399963).astype(np.float32)   # each class its own texture
        self.ncos, self.nsin = np.cos(ang), np.sin(ang)
        self.is_beach = self.id_rgb == 0xC4BD99
        self.beach_id = self._id(L_BASE, 0xC4BD99)
        # the shore's shape at ~120 m: the land's share round each pixel (a straight coast
        # 1/2, a bay more, a headland or an islet less); sand gathers in bays
        self.landfrac = box(box((~self.wide).astype(np.float32), 3), 2)
        # erodibility and sand cover
        base_rgb = self.id_rgb[self.base_lab]; comp_rgb = self.id_rgb[self.lab]
        sandy = (base_rgb == 0xA0A8B8) & ~np.isin(comp_rgb, [0x28965A, 0x6EA03C, 0xB09676, 0x96A060])
        k = np.ones((self.h, self.w), np.float32)
        k[sandy] = 0.15; k[base_rgb == 0xC4BD99] = 0.5; k[comp_rgb == 0xE8E8E2] = 0.1
        self.kmul = box(k, 1)
        self.sand = box(sandy.astype(np.float32), 1)

    def _id(self, layer, rgb):
        for i, t in enumerate(self.ids):
            if t == (layer, rgb):
                return i
        self.ids.append((layer, rgb))
        self.id_layer = np.append(self.id_layer, layer); self.id_rgb = np.append(self.id_rgb, rgb)
        return len(self.ids) - 1

    def _winds(self):
        """The prevailing wind's heading (unit vector it blows toward, x right, y down)
        per coarse pixel, from the winds layer's white arrows: each arrow's long axis,
        pointed at its wider end (the head), spread wide and averaged. Text (white
        with a dark outline) and short or round marks are left out."""
        h, w = self.h, self.w
        a = self.layers[L_WINDS]
        on = a[..., 3] > 128; rgb = a[..., :3].astype(np.int32)
        white = on & (rgb.min(-1) > 170)
        dark = on & (rgb.max(-1) < 110)
        lab, n = components(white & ~dilate(dilate(dark)))
        G = np.zeros((2, h, w))
        if n:
            ys, xs = np.nonzero(lab); L = lab[ys, xs]
            cnt = np.bincount(L, minlength=n + 1).astype(np.float64); cnt[0] = 1
            mx = np.bincount(L, xs, n + 1) / cnt; my = np.bincount(L, ys, n + 1) / cnt
            dx, dy = xs - mx[L], ys - my[L]
            sxx = np.bincount(L, dx * dx, n + 1) / cnt; syy = np.bincount(L, dy * dy, n + 1) / cnt
            sxy = np.bincount(L, dx * dy, n + 1) / cnt
            tr = sxx + syy; det = sxx * syy - sxy ** 2
            l1 = tr / 2 + np.sqrt(np.maximum(tr * tr / 4 - det, 0)); l2 = tr - l1
            ang = 0.5 * np.arctan2(2 * sxy, sxx - syy); ax, ay = np.cos(ang), np.sin(ang)
            p = dx * ax[L] + dy * ay[L]; q = np.abs(-dx * ay[L] + dy * ax[L])
            fw = p > 0
            wf = np.bincount(L[fw], q[fw], n + 1) / np.maximum(np.bincount(L[fw], minlength=n + 1), 1)
            wb = np.bincount(L[~fw], q[~fw], n + 1) / np.maximum(np.bincount(L[~fw], minlength=n + 1), 1)
            sgn = np.where(wf > wb, 1.0, -1.0)
            ok = (l1 > 3.0 * np.maximum(l2, 0.05)) & (np.sqrt(12 * l1) > 6) & (np.abs(wf - wb) > 0.08)
            ok[0] = False
            k = np.nonzero(ok)[0]
            iy, ix = np.rint(my[k]).astype(int), np.rint(mx[k]).astype(int)
            np.add.at(G[0], (iy, ix), sgn[k] * ax[k] * cnt[k]); np.add.at(G[1], (iy, ix), sgn[k] * ay[k] * cnt[k])
        for _ in range(3):
            G = np.stack([box(G[0], 10), box(G[1], 10)])
        m = np.hypot(G[0], G[1])
        G = np.where(m > 1e-9, G / np.maximum(m, 1e-9), np.array([np.cos(DUNE_HEADING), np.sin(DUNE_HEADING)])[:, None, None])
        return G.astype(np.float32)

    def _amplitude(self):
        rgb = self.id_rgb[self.base_lab]
        a = np.full(rgb.shape, 1.6, np.float32)
        for k, v in BASE_AMP.items():
            a[rgb == k] = v
        for _ in range(2):   # soften so the noise doesn't step at class borders
            a = sum(neighbours(a, dy, dx, 0) for dy, dx in shifts8() + [(0, 0)]) / 9
            a = a.astype(np.float32)
        return a

    def _surfaces(self):
        """Water surface of each wide water pixel (sea 0 m, a lake its rim's lowest
        land), spread 2 px onto the land so the shore stays above it."""
        lab, n = components(self.wide, conn8=False)
        S = np.full((self.h, self.w), np.nan, np.float32)
        border = np.zeros_like(self.wide); border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
        self.lakes = 0
        for c in range(1, n + 1):
            m = lab == c
            if (m & (self.deep | border)).any():
                S[m] = SEA
            else:
                rim = dilate(m) & ~self.wide
                S[m] = max(SEA, float(self.Hf[rim].min()) if rim.any() else float(self.Hf[m].max()) + 1)
                self.lakes += 1
        self.S_water = S.copy()
        for _ in range(2):
            nxt = S.copy()
            for dy, dx in shifts8():
                nb = neighbours(S, dy, dx, np.nan)
                upd = np.isnan(nxt) | (nb < nxt)
                nxt = np.where(upd & ~np.isnan(nb), nb, nxt)
            S = nxt
        self.S = S

    def _river_network(self):
        h, w = self.h, self.w
        R = thin(self.river | self.pond)
        ys, xs = np.nonzero(R)
        node = {(y, x): i for i, (y, x) in enumerate(zip(ys, xs))}
        N = len(node)
        # the painted width (px) at each centreline pixel: the biggest square of river
        # (2 x 2 to 4 x 4) that covers it; 1 for a line, diagonal or not
        thick = np.ones((h, w), np.float32)
        rv = np.pad(self.river_painted, 4).astype(np.int32)
        c = np.pad(np.cumsum(np.cumsum(rv, 0), 1), ((1, 0), (1, 0)))
        for k in (2, 3, 4):
            full = (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) == k * k   # block from (y, x)
            cov = np.zeros_like(full)
            for dy in range(k):
                for dx in range(k):
                    cov[dy:, dx:] |= full[:full.shape[0] - dy, :full.shape[1] - dx]
            cov = cov[4:4 + h, 4:4 + w]
            thick[cov] = k
        self.thick = thick[ys, xs]
        cand = {}
        ring = [(dy, dx) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2) if dy or dx]
        for i, (y, x) in enumerate(zip(ys, xs)):
            best = None
            for dy, dx in sorted(ring, key=lambda d: d[0] * d[0] + d[1] * d[1]):
                yy, xx = y + dy, x + dx
                if not (0 <= yy < h and 0 <= xx < w):
                    best = (y + dy, x + dx, SEA); break
                if self.wide[yy, xx] and not self.pond[yy, xx]:
                    s = self.S_water[yy, xx]
                    if best is None or s < best[2]:
                        best = (yy, xx, s)
            if best:
                cand[i] = best
        # one mouth per run of pixels along a shore: the lowest water it meets
        mm = np.zeros((h, w), bool)
        for i in cand:
            mm[ys[i], xs[i]] = True
        ml, mn = components(mm)
        recv = {}
        for c in range(1, mn + 1):
            members = [node[(y, x)] for y, x in zip(*np.nonzero(ml == c))]
            i = min(members, key=lambda m: (cand[m][2], self.Hf[ys[m], xs[m]]))
            recv[i] = cand[i]
        # a river joining two waters flows from the higher to the lower: a lake it leaves
        # is its source (the lake's outlet), not a second mouth, else the two floods meet
        # head to head mid-river and both chains start there, wide and blunt
        rl, rn = components(R)
        low = {}
        for i, (_, _, s) in recv.items():
            c = rl[ys[i], xs[i]]
            low[c] = min(low.get(c, np.inf), s)
        recv = {i: r for i, r in recv.items() if r[2] <= low[rl[ys[i], xs[i]]] + 0.5}
        # and of waters at one level, into the biggest (the sea, not a lake beside it)
        wl, _ = components(self.wide & ~self.pond)
        wsize = np.bincount(wl.ravel())
        body = {i: (wl[r[0], r[1]] if 0 <= r[0] < h and 0 <= r[1] < w else 0) for i, r in recv.items()}
        top = int(wsize[1:].max()) if len(wsize) > 1 else 1    # off the map: the sea, as big as any
        size = {i: (int(wsize[body[i]]) if body[i] else top) for i in recv}
        big = {}
        for i in recv:
            c = rl[ys[i], xs[i]]
            big[c] = max(big.get(c, 0), size[i])
        recv = {i: r for i, r in recv.items() if size[i] >= big[rl[ys[i], xs[i]]]}
        # parts with no mouth (a river into the sand) drain at their lowest pixel
        for c in range(1, rn + 1):
            members = [node[(y, x)] for y, x in zip(*np.nonzero(rl == c))]
            if not any(m in recv for m in members):
                low = min(members, key=lambda m: self.H[ys[m], xs[m]])
                recv[low] = (ys[low], xs[low], float(self.H[ys[low], xs[low]]))
        parent = np.full(N, -1); depth = np.full(N, -1); order = []
        q = deque()
        for i in sorted(recv, key=lambda i: recv[i][2]):
            depth[i] = 0; q.append(i)
        while q:
            i = q.popleft(); order.append(i)
            y, x = ys[i], xs[i]
            for dy, dx in sorted(shifts8(), key=lambda d: abs(d[0]) + abs(d[1])):
                j = node.get((y + dy, x + dx))
                if j is not None and depth[j] < 0:
                    depth[j] = depth[i] + 1; parent[j] = i; q.append(j)
        acc = np.ones(N, np.float32)
        for i in reversed(order):
            if parent[i] >= 0:
                acc[parent[i]] += acc[i]
        surf = np.zeros(N, np.float32)
        for i in order:
            target = self.Hf[ys[i], xs[i]] - 1.5
            base = recv[i][2] if parent[i] < 0 else surf[parent[i]]
            surf[i] = max(target, base)
        nchild = np.zeros(N, np.int32)
        for i in range(N):
            if parent[i] >= 0:
                nchild[parent[i]] += 1
        # chains: from the deepest leaf down, each stopping where it meets one already drawn
        # a one-pixel leaf beside its parent is the corner of a painted staircase, not a stream
        stub = np.zeros(N, bool)
        for i in range(N):
            if nchild[i] or parent[i] < 0:
                continue
            p = parent[i]; gp = parent[p]
            nb = [node[(ys[i] + dy, xs[i] + dx)] for dy, dx in shifts8() if (ys[i] + dy, xs[i] + dx) in node]
            stub[i] = len(nb) >= 2 and all(k == p or k == gp or parent[k] == p or parent[k] == gp for k in nb)
        for i in np.nonzero(stub)[0]:
            nchild[parent[i]] -= 1
        claimed = np.full(N, -1); chains = []
        for leaf in sorted([i for i in range(N) if nchild[i] == 0 and not stub[i]], key=lambda i: -depth[i]):
            path = [leaf]; i = leaf
            while claimed[i] < 0 and parent[i] >= 0 and claimed[parent[i]] < 0:
                i = parent[i]; path.append(i)
            end = parent[i] if parent[i] >= 0 and claimed[parent[i]] >= 0 else None
            if end is not None and len(path) <= 2:   # a spur off a thick stretch
                continue
            # a branch running alongside one already drawn is the other half of a wide river
            beside = sum(any(claimed[node[(ys[k] + dy, xs[k] + dx)]] >= 0 for dy, dx in shifts8()
                             if (ys[k] + dy, xs[k] + dx) in node) for k in path)
            if end is not None and beside >= 0.6 * len(path):
                continue
            for k in path:
                claimed[k] = len(chains)
            chains.append({'nodes': path, 'join': end, 'mouth': recv.get(path[-1]) if end is None else None})
        # loops in the painted network: draw the missing link as a short chain of its own
        # (not between two heads: rivers flowing apart from one wet divide, each narrowing
        # to its head there, have no water across it)
        heads = {ch['nodes'][0] for ch in chains if ch['nodes']}
        for i in range(N):
            y, x = ys[i], xs[i]
            for dy, dx in shifts8():
                j = node.get((y + dy, x + dx))
                if j is None or j < i or parent[i] == j or parent[j] == i or claimed[i] < 0 or claimed[j] < 0                         or (i in heads and j in heads):
                    continue
                u, v, steps = i, j, 0      # meet in the tree within 6 steps, else it's a loop
                while u != v and steps < 6:
                    if depth[u] >= depth[v] and parent[u] >= 0:
                        u = parent[u]
                    elif parent[v] >= 0:
                        v = parent[v]
                    else:
                        break
                    steps += 1
                if u != v:
                    chains.append({'nodes': [i, j], 'join': None, 'mouth': None, 'link': True})
        self.rys, self.rxs, self.acc, self.rsurf = ys, xs, acc, surf
        self.chains, self.claimed = chains, claimed
        self._one_mouth()

    def _one_mouth(self):
        """Where a river forks just before the sea (a painted line splitting round a
        pixel), it keeps one mouth: the branch that carries on its heading. The other
        branch's chain is emptied; tributaries to it go to the river."""
        xs, ys = self.rxs, self.rys
        for a, A in enumerate(self.chains):
            if A['mouth'] is None or not A['nodes'] or len(A['nodes']) > 8:
                continue
            top = A['nodes'][0]
            for b, B in enumerate(self.chains):
                if b == a or B['mouth'] is None or len(B['nodes']) < 6:
                    continue
                d = np.hypot(xs[B['nodes']] - xs[top], ys[B['nodes']] - ys[top])
                k = int(np.argmin(d))
                if d[k] > 2.5 or k < 4 or np.hypot(B['mouth'][1] - A['mouth'][1], B['mouth'][0] - A['mouth'][0]) > 10:
                    continue
                n = B['nodes']
                k0 = max(0, k - 8)                  # its heading over the last 8 nodes
                inc = np.array([xs[n[k]] - xs[n[k0]], ys[n[k]] - ys[n[k0]]], np.float64)
                da = np.array([A['mouth'][1] - xs[n[k]], A['mouth'][0] - ys[n[k]]], np.float64)
                db = np.array([B['mouth'][1] - xs[n[k]], B['mouth'][0] - ys[n[k]]], np.float64)
                cos = lambda u, v: float(u @ v / max(1e-9, np.linalg.norm(u) * np.linalg.norm(v)))
                if cos(inc, da) > cos(inc, db):
                    for i in n[k + 1:]:
                        self.claimed[i] = b          # its old tail: a tributary there joins the river
                    B['nodes'] = n[:k + 1] + A['nodes']; B['mouth'] = A['mouth']
                    for i in B['nodes']:
                        self.claimed[i] = b
                else:
                    for i in A['nodes']:
                        self.claimed[i] = b
                A['nodes'] = []
                break


# ---------------------------------------------------------------- detailed maps stamped in
VILLAGE_MAP = 'StartingVillage.png'       # beside the master, in Maps
VILLAGE_AT = (453.5, 267.0 + 11.0 / 12)   # its top-left corner in master px (chunks), north up:
                                          # fitted so its river runs on the master's hand-drawn one


class Village:
    """The starting village's detailed map (village.py reads it per block), stamped in
    block for block: its river exactly as drawn (bridged under the bridge), spliced into
    the river network and traced on upstream along the eroded valley; its roads,
    buildings, trees and fences into the Settlements layer."""

    def __init__(self, path, at):
        from village import read_village, STONE, ROAD, TREE, OTHER, BLOCKS
        self.at = at; self.bw, self.bh = BLOCKS
        self.cls, river, self.colour = read_village(path)
        m = river >= 0.5
        m2 = m.copy()
        for y, x in zip(*np.nonzero(self.cls == STONE)):          # the bridge: river both sides
            if (m[max(0, y - 3):y, x].any() and m[y + 1:y + 4, x].any()) or \
               (m[y, max(0, x - 3):x].any() and m[y, x + 1:x + 4].any()):
                m2[y, x] = True
        self.river = m2
        self.feature = np.isin(self.cls, [ROAD, STONE, TREE, OTHER])
        # its centreline, upstream (the bottom edge) to downstream (the left edge)
        R = thin(m2); ys, xs = np.nonzero(R)
        node = {(y, x): i for i, (y, x) in enumerate(zip(ys, xs))}
        a = int(np.argmax(ys * 1000 - np.abs(xs - xs.mean()))); b = int(np.argmin(xs * 1000 + ys))
        prev = {a: -1}; q = deque([a])
        while q:
            i = q.popleft()
            if i == b:
                break
            for dy, dx in shifts8():
                j = node.get((ys[i] + dy, xs[i] + dx))
                if j is not None and j not in prev:
                    prev[j] = i; q.append(j)
        path = [b]
        while prev[path[-1]] >= 0:
            path.append(prev[path[-1]])
        path = path[::-1]
        self.path = np.array([(xs[i] + 0.5, ys[i] + 0.5) for i in path], np.float64)   # blocks
        self.path[0, 1] = self.bh; self.path[-1, 0] = 0.0                              # to the edges
        self.width_m = 1.5 * m2.sum() / max(1, len(path))
        self.level = None

    def box(self, scale, origin=(0.0, 0.0)):
        bs = scale / 12.0
        return (self.at[0] - origin[0]) * scale, (self.at[1] - origin[1]) * scale, bs

    def path_px(self, scale, origin):
        X0, Y0, bs = self.box(scale, origin)
        return np.column_stack([X0 + self.path[:, 0] * bs - 0.5, Y0 + self.path[:, 1] * bs - 0.5])

    def blocks(self, xs, ys, scale, origin):
        """Block indices of fine pixels (centres) and whether they're in the map."""
        X0, Y0, bs = self.box(scale, origin)
        bx = np.floor((xs + 0.5 - X0) / bs).astype(np.int64); by = np.floor((ys + 0.5 - Y0) / bs).astype(np.int64)
        inside = (bx >= 0) & (bx < self.bw) & (by >= 0) & (by < self.bh)
        return np.clip(bx, 0, self.bw - 1), np.clip(by, 0, self.bh - 1), inside


def _trace_up(logA, start, avoid, cells, min_log=5.3):
    """From start (cell x, y), up the drainage: each step to the neighbour draining the
    most into it (after the first, less than it), until it drains under 10^min_log m^2."""
    h, w = logA.shape
    x, y = start; path = [(x, y)]; first = True
    for _ in range(cells):
        best = None
        for dy, dx in shifts8():
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w) or avoid(nx, ny):
                continue
            if (first or logA[ny, nx] < logA[y, x]) and (best is None or logA[ny, nx] > logA[best]):
                best = (ny, nx)
        if best is None or logA[best] < min_log:
            break
        y, x = best; path.append((x, y)); first = False
    return path


def _to_hills(E, logA, start, avoid, em, rise=12.0, radius=1500.0, min_log=4.5):
    """Cheapest path from start (cell x, y) to a cell rise steps higher where the drainage
    passes 10^4.5 m^2: a step costs its length, plus its climb (x12) and more for going
    down (x30), so it follows valley floors up. [] if none within radius metres."""
    import heapq
    h, w = E.shape; R = int(radius / em)
    x0, y0 = start; z0 = float(E[y0, x0])
    dist = {start: 0.0}; prev = {}; pq = [(0.0, x0, y0)]
    goal = None
    while pq:
        c, x, y = heapq.heappop(pq)
        if c > dist.get((x, y), np.inf):
            continue
        if E[y, x] >= z0 + rise and logA[y, x] >= min_log:
            goal = (x, y); break
        for dy, dx in shifts8():
            nx, ny = x + dx, y + dy
            if not (0 <= ny < h and 0 <= nx < w) or abs(nx - x0) > R or abs(ny - y0) > R or avoid(nx, ny):
                continue
            L = em * (1.41421356 if dx and dy else 1.0)
            dz = float(E[ny, nx] - E[y, x]) * STEP_M
            nc = c + L + 12.0 * max(dz, 0.0) + 30.0 * max(-dz, 0.0)
            if nc < dist.get((nx, ny), np.inf):
                dist[(nx, ny)] = nc; prev[(nx, ny)] = (x, y); heapq.heappush(pq, (nc, nx, ny))
    if goal is None:
        return []
    path = [goal]
    while path[-1] in prev:
        path.append(prev[path[-1]])
    return path[::-1]


def splice_village(polys, V, scale, mpp, origin, E=None, es=None, logA=None):
    """The village's river in place of the network's course through its map: the chain
    leaving it downstream follows the drawn river from where it comes in, chains inside
    it go, tributaries coming in end on it; above it, the drawn river carries on up
    the eroded valley (with E and logA). Returns the chain ids now meaning the village
    river (for tributaries that joined them)."""
    X0, Y0, bs = V.box(scale, origin)
    x1, y1 = X0 + V.bw * bs, Y0 + V.bh * bs

    def inb(P, pad):
        return (P[:, 0] >= X0 - pad) & (P[:, 0] < x1 + pad) & (P[:, 1] >= Y0 - pad) & (P[:, 1] < y1 + pad)

    vp = V.path_px(scale, origin)
    vp, _ = resample(vp, np.zeros((len(vp), 1)), 2.0 / mpp)
    vp = np.vstack([vp[:1], _movavg(vp, 5)[1:-1], vp[-1:]])
    leaving, gone, ends = [], [], []
    for k, (ch, P, A) in enumerate(polys):
        ins = inb(P, bs)
        if not ins.any():
            continue
        if ins.all():
            gone.append(k); continue
        last = int(np.nonzero(ins)[0].max())
        if last < len(P) - 1:
            leaving.append((k, last))
        else:
            ends.append((k, int(np.nonzero(ins)[0].min())))
    if not leaving:
        return set()
    km, lm = min(leaving, key=lambda t: np.hypot(*(polys[t[0]][1][t[1] + 1] - vp[-1])))
    ch, P, A = polys[km]
    # it carries on from the drawn river's exit: from its nearest point past the edge the
    # drawn river leaves by (a link across the map's corner would be cut by the map)
    ex, ey = vp[-1]; pad = 3 * bs
    side = [ex - X0, x1 - ex, ey - Y0, y1 - ey]
    e_ = int(np.argmin(side))
    out = [P[:, 0] < X0 - pad, P[:, 0] >= x1 + pad, P[:, 1] < Y0 - pad, P[:, 1] >= y1 + pad][e_]
    out[:lm + 1] = False
    if out.any():
        cand = np.nonzero(out)[0]
        lm = int(cand[np.argmin(np.hypot(P[cand, 0] - ex, P[cand, 1] - ey))]) - 1
    rem, Arem = P[lm + 1:], A[lm + 1:]
    link = np.linspace(vp[-1], rem[0], max(2, int(np.hypot(*(rem[0] - vp[-1])) * mpp / 2.0) + 1))[1:-1]
    nv = len(vp) + len(link)
    dist = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.vstack([vp, link, rem[:1]]), axis=0).T))])[:-1] * mpp
    Av = np.column_stack([Arem[0, 0] + (dist[-1] - dist) * 0.002 / STEP_M, np.full(nv, V.width_m),
                          np.full(nv, 1.0), np.zeros(nv)])
    newP, newA = np.vstack([vp, link, rem]), np.vstack([Av, Arem])
    j = len(vp)                                     # ease the joint
    a, b = max(0, j - 4), min(len(newP), j + len(link) + 14)
    for _ in range(2):
        newP[a:b] = _movavg(newP[a:b], 9) if b - a > 9 else newP[a:b]
    if logA is not None:
        e = scale / es; em = CHUNK_M / es
        sx, sy = int((vp[0, 0] + 0.5) / e), int((vp[0, 1] + 0.5) / e)
        avoid = lambda cx, cy: X0 - bs <= (cx + 0.5) * e < x1 + bs and Y0 - bs <= (cy + 0.5) * e < y1 + bs
        # the river comes down from the hills (the lore's "from the mountains"), not from
        # the lowest ground beside it: the cheapest climb from it, along valley floors and
        # never far downhill, to where a valley in higher ground gathers water, then on up
        # that valley's drainage; only if no hills are in reach, up the drainage from here
        up = []
        for la in (3.6, 4.0, 4.5):          # the nearest valley in the hills first
            up = _to_hills(E, logA, (sx, sy), avoid, em, min_log=la)
            if len(up) > 1:
                break
        if len(up) > 1:
            more = _trace_up(logA, up[-1], avoid, int(3000 / em), min_log=3.3)
            up = up + more[1:]
        else:
            up = _trace_up(logA, (sx, sy), avoid, int(4000 / em))
        if len(up) > 3:
            U = np.array([((cx + 0.5) * e - 0.5, (cy + 0.5) * e - 0.5) for cx, cy in up[::-1]], np.float64)
            U = np.vstack([U, vp[:1]])
            g = bilinear(E, (U[:, 0] + 0.5) / e - 0.5, (U[:, 1] + 0.5) / e - 0.5)
            sfu = np.maximum(np.minimum.accumulate(g) - 1.0, newA[0, 0])
            wu = np.linspace(2.5, V.width_m, len(U))
            U, Vu = chaikin(U, np.column_stack([sfu, wu]), 3)
            U, Vu = resample(U, Vu, 2.0 / mpp)
            Qu, Au, _ = migrate((U + 0.5) * mpp, Vu, 4241)
            Qu = Qu / mpp - 0.5
            newP, newA = np.vstack([Qu[:-1], newP]), np.vstack([Au[:-1], newA])
            print(f'  village river traced {len(Qu) * 2 / 1000:.1f} km upstream')
    polys[km] = (ch, newP, newA)
    V.level = float(np.mean(Av[:len(vp), 0]))
    alias = {id(polys[k][0]) for k in gone}
    for k, last in leaving:
        if k == km:
            continue
        c, P2, A2 = polys[k]
        if (len(P2) - 1 - last) * 2.0 < 2 * CHUNK_M:
            gone.append(k); alias.add(id(c))
        else:
            polys[k] = (c, P2[last + 1:], A2[last + 1:])
    for k, first in ends:                           # tributaries in: end on the village river
        c, P2, A2 = polys[k]
        P2, A2 = P2[:first + 1].copy(), A2[:first + 1]
        q = vp[np.argmin(np.sum((vp - P2[-1]) ** 2, 1))]
        polys[k] = (dict(c, join=None, village=True), np.vstack([P2, q]), np.vstack([A2, A2[-1:]]))
    for k in sorted(set(gone), reverse=True):
        del polys[k]
    return alias, ch


# ---------------------------------------------------------------- river geometry (fine)
def chaikin(pts, vals, n=3):
    for _ in range(n):
        if len(pts) < 3:
            break
        q = 0.75 * pts[:-1] + 0.25 * pts[1:]; r = 0.25 * pts[:-1] + 0.75 * pts[1:]
        qv = 0.75 * vals[:-1] + 0.25 * vals[1:]; rv = 0.25 * vals[:-1] + 0.75 * vals[1:]
        mid = np.empty((2 * len(q), 2)); mid[0::2] = q; mid[1::2] = r
        midv = np.empty((2 * len(q), vals.shape[1])); midv[0::2] = qv; midv[1::2] = rv
        pts = np.vstack([pts[:1], mid[1:-1], pts[-1:]]); vals = np.vstack([vals[:1], midv[1:-1], vals[-1:]])
    return pts, vals


def resample(pts, vals, step):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] <= 0:
        return pts[:1], vals[:1]
    t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    P = np.stack([np.interp(t, s, pts[:, k]) for k in range(2)], 1)
    V = np.stack([np.interp(t, s, vals[:, k]) for k in range(vals.shape[1])], 1)
    return P, V


def _movavg(a, n):
    """Moving average over n points along axis 0, the ends padded with their values."""
    k = int(n) // 2
    if k < 1 or len(a) < 3:
        return a.copy()
    pad = [(k, k)] + [(0, 0)] * (a.ndim - 1)
    c = np.cumsum(np.pad(a, pad, mode='edge'), axis=0)
    c = np.concatenate([np.zeros((1,) + a.shape[1:]), c])
    return (c[2 * k + 1:] - c[:-2 * k - 1]) / (2 * k + 1)


def _movmax(a, n):
    k = int(n) // 2
    out = a.copy()
    for j in range(1, k + 1):
        out[j:] = np.maximum(out[j:], a[:-j]); out[:-j] = np.maximum(out[:-j], a[j:])
    return out


def _j0(t):
    """Bessel J0: down-valley length over channel length of a sine-generated curve."""
    phi = np.linspace(0, np.pi, 65)
    return float(np.mean(np.cos(t * np.sin(phi))))


def _simplify(P, tol, maxn):
    """Douglas-Peucker: which points to keep (within tol, no run longer than maxn)."""
    keep = np.zeros(len(P), bool); keep[0] = keep[-1] = True
    stack = [(0, len(P) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, d = P[i], P[j] - P[i]; L = np.hypot(d[0], d[1]); seg = P[i + 1:j]
        dist = (np.abs(d[0] * (seg[:, 1] - a[1]) - d[1] * (seg[:, 0] - a[0])) / L if L > 1e-9
                else np.hypot(seg[:, 0] - a[0], seg[:, 1] - a[1]))
        k = int(np.argmax(dist))
        if dist[k] > tol or j - i > maxn:
            m = i + 1 + k if dist[k] > tol else (i + j) // 2
            keep[m] = True; stack += [(i, m), (m, j)]
    return keep


def meander(P, V, seed):
    """A river's channel round its valley line P (metres, a point every 2 m; V: surface
    in steps, width in m). Real meander form (Leopold & Wolman; Kinoshita's sine-generated
    curve): the channel's angle to the valley swings theta0 sin(phi) (+ skew), with a
    down-valley wavelength of ~11 widths; theta0 is large on gentle lowland grades (loops,
    goose necks) and small on steep ones (a nearly straight mountain stream).
    Returns the channel (metres, every 2 m) and its columns: surface, width (m),
    floodplain width beyond the bank (m), bend (signed, + turning toward +normal: its
    inner bank; |bend| 1 at a tight bend)."""
    n = len(P)
    if n < 6:
        return P, np.column_stack([V[:, 0], V[:, 1], np.full(n, 3.0), np.zeros(n)])
    # the valley line: the coarse river's course, smoothed over ~50 m, ends held
    Ps = _movavg(P, 25)
    i = np.arange(n); wt = np.clip(np.minimum(i, n - 1 - i) / 12.0, 0, 1)[:, None]
    Ps = P * (1 - wt) + Ps * wt
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(Ps, axis=0).T))])
    L = s[-1]
    T = np.gradient(Ps, axis=0); T /= np.maximum(np.hypot(T[:, 0], T[:, 1]), 1e-9)[:, None]
    N = np.stack([-T[:, 1], T[:, 0]], 1)
    surf, wid = V[:, 0], V[:, 1]
    grade = np.abs(_movavg(-np.gradient(surf * STEP_M, s), 250))
    f = np.clip(1.0 - grade / 0.02, 0.08, 1.0)
    sy = seed * 0.6180339 % 1.0 * 1000.0
    wid = wid * (1.0 + 0.15 * vnoise(s / 150.0, np.full(n, sy), 92))
    # small streams bend gently (the starting village's, StartingVillage.png: ~3.5 m,
    # bends ~60-70 m apart, no loops); loops come in from ~14 m wide
    small = np.clip(0.45 + (wid - 3.0) / 20.0, 0.45, 1.0)
    theta0 = np.clip(1.5 * f * small * (0.85 + 0.3 * vnoise(s / 500.0, np.full(n, sy), 93)), 0.05, 1.85)
    lam = np.maximum(60.0, 11.0 * wid) * (1.0 + 0.2 * vnoise(s / 300.0, np.full(n, sy), 94))
    # walk the channel by arc length (1 m), finding where down the valley each step is
    J0 = np.array([_j0(t) for t in np.linspace(0, 2.0, 41)])
    m = int(np.ceil(L / 0.25)) + 2                       # J0 >= ~0.3 at theta0 1.85
    sig = np.arange(m, dtype=np.float64)
    X = sig * 0.8
    for _ in range(4):
        th0 = np.interp(np.clip(X, 0, L), s, theta0); lm = np.interp(np.clip(X, 0, L), s, lam)
        Lam = lm / np.interp(th0, np.linspace(0, 2.0, 41), J0)      # channel length a meander
        phi = -0.5 * np.pi + (seed % 7) + 2 * np.pi * np.concatenate([[0], np.cumsum(1.0 / Lam[:-1])])
        th = th0 * np.sin(phi) + th0 ** 3 * (np.cos(3 * phi) / 32.0 - np.sin(3 * phi) / 192.0)
        X = np.concatenate([[0], np.cumsum(np.cos(th[:-1]))])
    end = int(np.searchsorted(X, L))
    if end >= m:
        end = m - 1
    X, th, Lam = X[:end + 1], th[:end + 1], Lam[:end + 1]
    X *= L / max(X[-1], 1e-9)
    Y = np.concatenate([[0], np.cumsum(np.sin(th[:-1]))])
    win = int(np.median(Lam))
    Y = Y - _movavg(Y, win)                              # centred on the valley line
    taper = np.clip(np.minimum(X, L - X) / max(1.0, 0.8 * float(np.median(lam))), 0, 1)
    Y *= taper * taper * (3 - 2 * taper)
    px = np.interp(X, s, Ps[:, 0]) + np.interp(X, s, N[:, 0]) * Y
    py = np.interp(X, s, Ps[:, 1]) + np.interp(X, s, N[:, 1]) * Y
    Q = np.stack([px, py], 1)[::2]
    Xq, Yq = X[::2], Y[::2]
    if len(Q) < 2 or np.hypot(*(Q[-1] - Ps[-1])) > 0.5:
        Q = np.vstack([Q, Ps[-1:]]); Xq = np.append(Xq, L); Yq = np.append(Yq, 0.0)
    sq = np.interp(Xq, s, surf); wq = np.interp(Xq, s, wid)
    belt = _movmax(np.abs(Yq), max(3, int(np.median(Lam)) // 2))
    fpw = belt + 0.5 * wq + 3.0
    # bends: the channel's turning per metre, as a share of a tight bend's (~0.35 / width)
    hd = np.unwrap(np.arctan2(*np.gradient(Q, axis=0)[:, ::-1].T))
    ds = np.maximum(np.hypot(*np.gradient(Q, axis=0).T), 1e-6)
    kap = _movavg(np.gradient(hd) / ds, 5)
    bend = np.clip(kap * wq / 0.35, -1, 1) * np.clip((wq - 4.0) / 4.0, 0, 1)
    return Q, np.column_stack([sq, wq, fpw, bend])


def _cutoff(C, X, w0, ds):
    """One neck cutoff, if two stretches of the channel far apart along it have come
    within a width of each other: the loop between goes (returned, an oxbow)."""
    step = max(1, int(round(0.5 * w0 / ds)))
    idx = np.arange(0, len(C), step)
    S = C[idx]; cell = 1.1 * w0
    key = np.floor(S / cell).astype(np.int64)
    buckets = {}
    for k, (kx, ky) in enumerate(key):
        buckets.setdefault((kx, ky), []).append(k)
    gap = int(np.ceil(6.0 * w0 / (ds * step)))
    for k, (kx, ky) in enumerate(key):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in buckets.get((kx + dx, ky + dy), ()):
                    if j > k + gap and np.hypot(*(S[j] - S[k])) < 1.0 * w0:
                        a, b = idx[k], idx[j]
                        loop = C[a:b + 1].copy()
                        return np.vstack([C[:a + 1], C[b:]]), np.concatenate([X[:a + 1], X[b:]]), loop
    return C, X, None


def migrate(P, V, seed, pins=()):
    """A river's channel round its valley line P (metres, a point every 2 m; V: surface
    in steps, width in m), grown the way meanders grow (Howard & Knutson 1984): each
    stretch of bank moves outward at a rate set by the channel's curvature there and,
    more, just upstream (R1 = -R0 + 2.5 x the upstream-weighted mean of R0), so bends
    swell, skew downstream and grow lobes, until two loops touch and the neck is cut,
    leaving an oxbow. Free on gentle grades, held within a belt on steep ones and in
    narrow valleys, it runs until the river's sinuosity is reached (lowland 2-2.6,
    small streams ~1.4, steep ones ~1.1).
    Returns the channel (metres, every 2 m), its columns (surface, width m, floodplain
    beyond the bank m, bend), and the oxbows [(polyline m, width m, surface)], oldest first."""
    n = len(P)
    if n < 12:
        Q, A = meander(P, V, seed)
        return Q, A, []
    Ps = _movavg(P, 25)
    i = np.arange(n); wt = np.clip(np.minimum(i, n - 1 - i) / 12.0, 0, 1)[:, None]
    Ps = P * (1 - wt) + Ps * wt
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(Ps, axis=0).T))]); L = s[-1]
    Tv = np.gradient(Ps, axis=0); Tv /= np.maximum(np.hypot(Tv[:, 0], Tv[:, 1]), 1e-9)[:, None]
    Nv = np.stack([-Tv[:, 1], Tv[:, 0]], 1)
    surf = V[:, 0]
    sy = seed * 0.6180339 % 1.0 * 1000.0
    wid = V[:, 1] * (1.0 + 0.15 * vnoise(s / 150.0, np.full(n, sy), 92))
    grade = np.abs(_movavg(-np.gradient(surf * STEP_M, s), 250))
    f = np.clip(1.0 - grade / 0.02, 0.08, 1.0)
    small = np.clip(0.35 + (wid - 3.0) / 25.0, 0.35, 1.0)
    w0 = float(np.median(wid))
    # no river meanders evenly along its length: reaches held straight (a harder bed,
    # a terrace, a valley narrows) alternate with free ones, some tens of widths each
    reach = np.clip(0.5 + 0.75 * vnoise(s / (35.0 * w0), np.full(n, sy + 311.0), 98), 0.1, 1.0)
    free = f * small * reach
    ds = float(np.clip(0.35 * w0, 1.5, 12.0))
    jit = 0.5 + 0.5 * float(_hash(np.array([seed]), np.array([7]), 97)[0])
    # sinuosity: a small stream 1.2-1.5, a free lowland river 1.8-2.4 (Leopold & Wolman)
    target = 1.0 + 1.25 * float(np.mean(free)) * (0.7 + 0.6 * jit)
    belt = np.clip(7.0 * wid, 20.0, 500.0) * (0.25 + 0.75 * f)
    X = np.linspace(0, L, max(3, int(L / ds) + 1))
    Cc = np.column_stack([np.interp(X, s, Ps[:, 0]), np.interp(X, s, Ps[:, 1])])
    nx_, ny_ = np.interp(X, s, Nv[:, 0]), np.interp(X, s, Nv[:, 1])
    y0 = 0.3 * w0 * vnoise(X / (5 * w0), np.full(len(X), sy), 95) + 0.15 * w0 * vnoise(X / (2 * w0), np.full(len(X), sy), 96)
    y0 *= np.clip(np.minimum(X, L - X) / (3 * w0), 0, 1)
    Cc = Cc + np.column_stack([nx_, ny_]) * y0[:, None]
    Ld = 2.5 * w0; g = np.exp(-np.arange(int(6 * Ld / ds) + 1) * ds / Ld)
    E0 = 0.08 * w0
    oxbows = []
    endz = min(8.0 * w0 + 20.0, 0.3 * L)
    pins = np.asarray(pins, np.float64)
    for it in range(1500):
        pin = np.clip(np.minimum(X, L - X) / endz, 0, 1)
        for p in pins:                 # a confluence holds the channel too (pins: metres along)
            pin = np.minimum(pin, np.clip(np.abs(X - p) / (0.6 * endz), 0, 1))
        pin = pin * pin * (3 - 2 * pin)
        d = np.gradient(Cc, axis=0); sl = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
        hd = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        kap = np.gradient(hd) / sl
        wl = np.interp(X, s, wid); fl = np.interp(X, s, free)
        R0 = np.clip(kap * wl, -1.2, 1.2)
        up = np.convolve(R0, g)[:len(R0)] / np.convolve(np.ones_like(R0), g)[:len(R0)]
        R1 = -R0 + 2.5 * up
        nrm = np.column_stack([-d[:, 1], d[:, 0]]) / sl[:, None]
        v = -E0 * (0.15 + 0.85 * fl) * R1
        # held in the belt round the valley line
        vx, vy = np.interp(X, s, Ps[:, 0]), np.interp(X, s, Ps[:, 1])
        nvx, nvy = np.interp(X, s, Nv[:, 0]), np.interp(X, s, Nv[:, 1])
        lat = (Cc[:, 0] - vx) * nvx + (Cc[:, 1] - vy) * nvy
        bl = np.interp(X, s, belt)
        outward = lat * v * (nrm[:, 0] * nvx + nrm[:, 1] * nvy) > 0
        v = np.where(outward, v * np.clip((bl - np.abs(lat)) / (0.4 * bl), 0, 1), v)
        v *= pin                       # heads and confluences stay where the network has them
        Cc = Cc + nrm * v[:, None]
        sc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(Cc, axis=0).T))])
        t = np.linspace(0, sc[-1], max(3, int(sc[-1] / ds) + 1))
        Cc = np.column_stack([np.interp(t, sc, Cc[:, 0]), np.interp(t, sc, Cc[:, 1])]); X = np.interp(t, sc, X)
        if it % 4 == 3:
            Cc, X, loop = _cutoff(Cc, X, w0, ds)
            if loop is not None:
                oxbows.append((loop, w0, None))
        if sc[-1] / L >= target:
            break
    # the channel every 2 m and its columns
    sc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(Cc, axis=0).T))])
    t = np.linspace(0, sc[-1], max(2, int(sc[-1] / 2.0) + 1))
    Q = np.column_stack([np.interp(t, sc, Cc[:, 0]), np.interp(t, sc, Cc[:, 1])]); Xq = np.interp(t, sc, X)
    Q[0], Q[-1] = Ps[0], Ps[-1]
    sq = np.interp(Xq, s, surf); wq = np.interp(Xq, s, wid)
    lat = (Q[:, 0] - np.interp(Xq, s, Ps[:, 0])) * np.interp(Xq, s, Nv[:, 0]) +           (Q[:, 1] - np.interp(Xq, s, Ps[:, 1])) * np.interp(Xq, s, Nv[:, 1])
    # the floodplain is the meander belt round the valley line, not a distance from the
    # channel (that draws a circle round every loop): from each point it reaches the
    # belt's edge on its own side (the belt less how far out it is), and the crossings,
    # near the valley line, reach both edges
    al = np.abs(lat)
    fpw = np.maximum(_movmax(al, max(3, int(12 * w0 / 2.0))) - al, 0.0) + 1.5 * wq + 3.0
    dq = np.gradient(Q, axis=0)
    hd = np.unwrap(np.arctan2(dq[:, 1], dq[:, 0])); dsq = np.maximum(np.hypot(dq[:, 0], dq[:, 1]), 1e-6)
    kap = _movavg(np.gradient(hd) / dsq, 5)
    bend = np.clip(kap * wq / 0.35, -1, 1) * np.clip((wq - 4.0) / 4.0, 0, 1)
    # oxbows: the loop less its plugged ends, at the river's level where it was cut
    out = []
    for loop, w_, _ in oxbows:
        cut = max(1, int(1.5 * w0 / ds))
        if len(loop) > 2 * cut + 3:
            lp = loop[cut:-cut]
            k = int(np.argmin(np.sum((Q - lp[len(lp) // 2]) ** 2, 1)))
            out.append((lp, 0.85 * w_, float(sq[k])))
    return Q, np.column_stack([sq, wq, fpw, bend]), out


def river_segments(C, scale, E=None, es=None, logA=None, village=None, origin=(0.0, 0.0)):
    """All river segments in fine pixels: x0 y0 x1 y1 surf0 surf1 width0 width1
    floodplain0 floodplain1 (px) bend0 bend1. With the eroded height E (es pixels a
    chunk), each river's level is put at least 1.4 m under the ground at its banks, and
    never rises downstream, so no channel sits up on a ridge."""
    mpp = CHUNK_M / scale
    # by discharge (hydraulic geometry: width as its square root; acc, the river pixels
    # upstream, stands for it): a headwater 3 m, a tributary 5-12 m, a trunk 20-45 m;
    # never narrower than painted (a reach painted 2-4 px wide: 30-75 m, a major river)
    width_m = np.minimum(80.0, np.maximum(np.clip(1.0 + 2.2 * np.sqrt(C.acc), 3.0, 45.0),
                                          np.where(C.thick > 1, 22.0 * (C.thick - 1.0) + 8.0, 0.0)))

    def fine_of(u, v):
        """Fine pixel centre whose warped read lands on coarse point (u, v)."""
        x = (u + 0.5) * scale - 0.5; y = (v + 0.5) * scale - 0.5
        for _ in range(3):
            du, dv = WARP(np.array([(x + 0.5) * mpp]), np.array([(y + 0.5) * mpp]))
            x = (u + 0.5 - du[0]) * scale - 0.5; y = (v + 0.5 - dv[0]) * scale - 0.5
        return x, y

    polys, oxbows = [], {}
    joins = {}
    for ch in C.chains:
        if ch['nodes'] and ch['join'] is not None:
            joins.setdefault(int(C.claimed[ch['join']]), []).append(ch['join'])
    for ci, ch in enumerate(C.chains):
        nodes = ch['nodes']
        if not nodes:
            continue
        pts = [(C.rxs[i], C.rys[i]) for i in nodes]
        vals = [(C.rsurf[i], width_m[i]) for i in nodes]
        if ch['join'] is not None:
            # it meets the river it joins at its own width (the river's would swell its end)
            j = ch['join']; pts.append((C.rxs[j], C.rys[j])); vals.append((C.rsurf[j], width_m[nodes[-1]]))
        elif ch['mouth'] is not None:
            my, mx, ms = ch['mouth']; i = nodes[-1]
            pts.append((mx, my))
            vals.append((min(C.rsurf[i], max(ms, SEA)), width_m[i]))
        P = np.array([fine_of(u, v) for u, v in pts], np.float64)
        V = np.array(vals, np.float64)
        P, V = chaikin(P, V, 3)
        P, V = resample(P, V, 2.0 / mpp)       # a point every 2 m
        if len(V) > 8:                           # widths change over some 60 m, not at a node
            V[:, 1] = _movavg(_movavg(V[:, 1], 31), 31)
        vill = False
        if village is not None:
            # a river rising in the village (its drawn stream, nothing joining it on the
            # way to the sea) stays the stream it is there, not the width its painted
            # mouth would give it, and meanders at that width
            X0, Y0, bs = village.box(scale, origin)
            pad = 1.5 * scale                 # its first node: within a master pixel and a half
            if X0 - pad <= P[0, 0] < X0 + village.bw * bs + pad and Y0 - pad <= P[0, 1] < Y0 + village.bh * bs + pad:
                V[:, 1] = np.minimum(V[:, 1], 1.3 * village.width_m); vill = True
        n0 = nodes[0]
        at_lake = C.wide[max(0, C.rys[n0] - 2):C.rys[n0] + 3, max(0, C.rxs[n0] - 2):C.rxs[n0] + 3].any()
        if not vill and not at_lake and V[0, 1] > 6.0 and len(V) > 4:
            # a river's head is never its full width: a wide painted reach that starts
            # (a lake's outlet aside) narrows to a point over a few widths, not a blunt end
            d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]) * mpp
            r = np.clip(d / (5.0 * V[0, 1]), 0, 1); r = r * r * (3 - 2 * r)
            V[:, 1] = np.maximum(3.0, V[:, 1] * (0.12 + 0.88 * r))
        cache = C.__dict__.setdefault('_migrated', {})     # the same channels at every scale
        if ci not in cache:
            # where tributaries join it, metres along it
            sP = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]) * mpp
            pins = []
            for j in joins.get(ci, ()):
                q = np.array(fine_of(C.rxs[j], C.rys[j]))
                pins.append(float(sP[int(np.argmin(np.sum((P - q) ** 2, 1)))]))
            cache[ci] = migrate((P + 0.5) * mpp, V, ci * 7919 + 13, pins)
        Qm, A, ox = cache[ci]
        polys.append((ch, Qm / mpp - 0.5, A.copy()))
        oxbows[id(ch)] = [(lp / mpp - 0.5, w_ / mpp, sf) for lp, w_, sf in ox]
    alias, vch = set(), None
    if village is not None:
        r = splice_village(polys, village, scale, mpp, origin, E, es, logA)
        if r:
            alias, vch = r
    if E is not None:
        em = CHUNK_M / es
        for k, (ch, P, A) in enumerate(polys):
            if len(P) < 3:
                continue
            Q = (P + 0.5) * mpp
            T = np.gradient(Q, axis=0); T /= np.maximum(np.hypot(T[:, 0], T[:, 1]), 1e-9)[:, None]
            off = (0.5 * A[:, 1] + 4.0)[:, None] * np.stack([-T[:, 1], T[:, 0]], 1)
            banks = [bilinear(E, (Q[:, 0] + sg * off[:, 0]) / em - 0.5, (Q[:, 1] + sg * off[:, 1]) / em - 0.5)
                     for sg in (-1.0, 1.0)]
            ground = _movavg(np.minimum(*banks), 13)
            A = A.copy()
            A[:, 0] = np.maximum(np.minimum.accumulate(np.minimum(A[:, 0], ground - 1.0)), SEA)
            polys[k] = (ch, P, A)
            if ch is vch:
                ins = village.blocks(P[:, 0], P[:, 1], scale, origin)[2]
                if ins.any():
                    village.level = float(np.mean(A[ins, 0]))
    # tributaries end on the river they join, wherever its channel went: the last
    # stretch eased across to it
    # (and where its channel first meets that river's, it has joined: each meanders on
    # its own, so near the confluence one could otherwise cross the other's loops)
    by_chain = {id(ch): (P, A) for ch, P, A in polys}
    for a in alias:
        by_chain[a] = by_chain[id(vch)]
    joined = {}
    for n_, (ch, P, A) in enumerate(polys):
        if ch['join'] is not None and len(P) > 1 and id(C.chains[C.claimed[ch['join']]]) in by_chain:
            Q, AQ = by_chain[id(C.chains[C.claimed[ch['join']]])]
            reach = (12.0 * float(np.max(AQ[:, 1])) + 60.0) / mpp
            qn = np.nonzero(np.sum((Q - P[-1]) ** 2, 1) < (2 * reach) ** 2)[0]
            pn = np.nonzero(np.sum((P - P[-1]) ** 2, 1) < reach ** 2)[0]
            if len(qn) and len(pn) > 1:
                pn = pn[pn >= pn.min()]
                d2 = np.sum((P[pn, None, :] - Q[None, qn, :]) ** 2, 2)
                kq = np.argmin(d2, 1)
                touch = np.sqrt(d2[np.arange(len(pn)), kq]) < 0.5 * (AQ[qn[kq], 1] + A[pn, 1]) / mpp
                if touch.any():
                    cut = int(pn[np.argmax(touch)]) + 1
                    if 1 < cut < len(P):
                        P, A = P[:cut].copy(), A[:cut].copy()
                        polys[n_] = (ch, P, A)
            k = int(np.argmin(np.sum((Q - P[-1]) ** 2, 1)))
            # two meeting it at one point (from either bank) read as rivers crossing: a
            # later one comes in a few of its widths downstream
            taken = joined.setdefault(id(Q), [])
            gap = int(4.0 * float(AQ[k, 1]) / 2.0) + 3            # points, 2 m apart
            while any(abs(k - t) < gap for t in taken) and k + 1 < len(Q):
                k = min(len(Q) - 1, max(t for t in taken if abs(k - t) < gap) + gap)
            taken.append(k)
            off = Q[k] - P[-1]
            nr = min(len(P) - 1, max(2, int(np.hypot(*off) * 3)))
            r = np.clip((np.arange(len(P)) - (len(P) - 1 - nr)) / nr, 0, 1)
            P += (r * r * (3 - 2 * r))[:, None] * off
    C._polys = polys                                   # for debugging
    segs = []
    for ch, P, A in polys:
        if len(P) < 2:
            continue
        keep = _simplify(P, 0.2, 12)
        Pk, Ak = P[keep], A[keep]
        w = Ak[:, 1] / mpp; fp = Ak[:, 2] / mpp
        segs.append(np.column_stack([Pk[:-1, 0], Pk[:-1, 1], Pk[1:, 0], Pk[1:, 1], Ak[:-1, 0], Ak[1:, 0],
                                     w[:-1], w[1:], fp[:-1], fp[1:], Ak[:-1, 3], Ak[1:, 3], np.zeros(len(Pk) - 1)]))
        # its oxbows: the newer half still water, the older ones silted to wet hollows (scars)
        ox = oxbows.get(id(ch), [])
        for j, (lp, wpx, sf) in enumerate(ox):
            if village is not None and village.blocks(lp[:, 0], lp[:, 1], scale, origin)[2].any():
                continue
            k = int(np.argmin(np.sum((P - lp[len(lp) // 2]) ** 2, 1)))
            lev = min(sf, A[k, 0]) if E is not None else sf
            kind = 1.0 if j >= len(ox) // 2 else 2.0
            lp, _ = resample(lp, np.zeros((len(lp), 1)), 4.0 / mpp)
            if len(lp) < 2:
                continue
            m = len(lp) - 1
            segs.append(np.column_stack([lp[:-1, 0], lp[:-1, 1], lp[1:, 0], lp[1:, 1], np.full(m, lev), np.full(m, lev),
                                         np.full(m, wpx), np.full(m, wpx), np.zeros(m), np.zeros(m),
                                         np.zeros(m), np.zeros(m), np.full(m, kind)]))
    return np.vstack(segs).astype(np.float64)


# ---------------------------------------------------------------- fine sampling
def catmull_rom(G, u, v):
    """Bicubic of grid G at (u, v) (grid units), clamped to the middle four taps."""
    h, w = G.shape
    iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    tu, tv = (u - iu).astype(np.float32), (v - iv).astype(np.float32)

    def wts(t):
        t2, t3 = t * t, t * t * t
        return (-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1, -1.5 * t3 + 2 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2)

    wu, wv = wts(tu), wts(tv)
    out = np.zeros(u.shape, np.float32)
    lo = np.full(u.shape, np.inf, np.float32); hi = np.full(u.shape, -np.inf, np.float32)
    for j in range(4):
        yy = np.clip(iv + j - 1, 0, h - 1)
        row = np.zeros(u.shape, np.float32)
        for i in range(4):
            g = G[yy, np.clip(iu + i - 1, 0, w - 1)]
            row += wu[i] * g
            if i in (1, 2) and j in (1, 2):
                lo = np.minimum(lo, g); hi = np.maximum(hi, g)
        out += wv[j] * row
    return np.clip(out, lo, hi)


def vote(lab, u, v):
    """The label with most bilinear weight among the four nearest pixels."""
    h, w = lab.shape
    iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    tu, tv = (u - iu).astype(np.float32), (v - iv).astype(np.float32)
    x0, x1 = np.clip(iu, 0, w - 1), np.clip(iu + 1, 0, w - 1)
    y0, y1 = np.clip(iv, 0, h - 1), np.clip(iv + 1, 0, h - 1)
    L = [lab[y0, x0], lab[y0, x1], lab[y1, x0], lab[y1, x1]]
    W = [(1 - tu) * (1 - tv), tu * (1 - tv), (1 - tu) * tv, tu * tv]
    best = L[0].copy(); bests = np.full(u.shape, -1.0, np.float32)
    for a in range(4):
        s = sum(np.where(L[b] == L[a], W[b], 0) for b in range(4))
        take = s > bests
        best = np.where(take, L[a], best); bests = np.where(take, s, bests)
    return best


def bilinear(G, u, v):
    h, w = G.shape
    iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    tu, tv = (u - iu).astype(np.float32), (v - iv).astype(np.float32)
    x0, x1 = np.clip(iu, 0, w - 1), np.clip(iu + 1, 0, w - 1)
    y0, y1 = np.clip(iv, 0, h - 1), np.clip(iv + 1, 0, h - 1)
    return (G[y0, x0] * (1 - tu) + G[y0, x1] * tu) * (1 - tv) + (G[y1, x0] * (1 - tu) + G[y1, x1] * tu) * tv


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


class Fine:
    """Fills the fine layers band by band. Two passes:
    E is None: the erosion's input (a coarser grid): the painted relief, noise to
        seed the valleys, painted rivers cut in; water and rivers are its outlets.
    E given:   the output: the eroded height read bicubic, a little fine noise, the
        rivers and creeks cut crisp, coasts and lake shores on their level's contour,
        and every pixel's biome chosen by where it was painted and how the ground lies."""

    def __init__(self, C, scale, segs, E=None, logA=None, escale=None, hollow=None, village=None, origin=(0.0, 0.0)):
        self.C, self.s = C, scale
        self.village, self.origin = village, origin
        self.W, self.H = C.w * scale, C.h * scale
        self.mpp = CHUNK_M / scale
        self.segs, self.E, self.logA, self.es, self.hollow = segs, E, logA, escale, hollow
        if E is not None:
            em = CHUNK_M / escale
            r = max(1, int(round(30.0 / em)))                       # ~30 m
            self.tpi = (E - box(E, r)).astype(np.float32)           # + on ridges, - in valleys (steps)
            self.wetS = box(logA, max(1, r // 3))
            # shores are read off the ground smoothed to ~20 m, and drown only valleys
            # ~100 m and wider: a shore at block scale is a smooth line, not every gully
            self.Es = box(E, max(1, int(round(10.0 / em))))
            self.tpiL = (self.Es - box(E, max(2, int(round(90.0 / em))))).astype(np.float32)
            self.hollow = box(hollow, max(1, int(round(6.0 / em))))
        reach = np.maximum(0.5 * segs[:, 6] + segs[:, 8], 0.5 * segs[:, 7] + segs[:, 9])
        self.seg_r = reach + 30.0 / self.mpp + 2                    # carve reach, px
        self.seg_box = np.column_stack([np.minimum(segs[:, 0], segs[:, 2]) - self.seg_r,
                                        np.maximum(segs[:, 0], segs[:, 2]) + self.seg_r,
                                        np.minimum(segs[:, 1], segs[:, 3]) - self.seg_r,
                                        np.maximum(segs[:, 1], segs[:, 3]) + self.seg_r])
        W, H = self.W, self.H
        self.height = np.zeros((H, W), np.float32)
        self.is_river = np.zeros((H, W), bool)
        if E is None:
            self.fixed = np.zeros((H, W), np.uint8)
            self.kmul = np.zeros((H, W), np.float32)
        else:
            self.comp = np.zeros((H, W), np.uint16)      # composite id
            self.base = np.zeros((H, W), np.uint16)      # base layer id

    def _rivers(self, h, water, y0, y1, level=False):
        """Cut the rivers in: the channel (deepest toward the outer bank of a bend), a
        point bar on the inner bank of each bend (sand just above the water), the
        floodplain flat a step above the water as wide as the meander belt, and the
        valley sides graded down to it; oxbow lakes (still water) and silted oxbow scars.
        level: the erosion's input, the channel held at the floodplain's level so the
        land grades to the water, not the bed.
        Returns the height, the channel, the bars, the floodplain (channel included) and
        a dict of what the biomes read: 'ox' oxbow water, 'scar', 'wet' (riparian, 1 at
        the bank fading over ~10 m + half a width), 'scroll' (+ swale / - ridge on the
        inner bends' scroll bars)."""
        shp = h.shape
        riv = np.zeros(shp, bool); bar = np.zeros(shp, bool); corr = np.zeros(shp, bool)
        ox = np.zeros(shp, bool); scar = np.zeros(shp, bool)
        wetb = np.zeros(shp, np.float32); scroll = np.zeros(shp, np.float32)
        bed = np.full(shp, np.inf, np.float32)
        barh = np.full(shp, np.inf, np.float32)
        lev = np.full(shp, np.inf, np.float32)
        oxh = np.full(shp, np.inf, np.float32)
        prof = np.full(shp, np.inf, np.float32)
        wgt = np.zeros(shp, np.float32)
        bx = self.seg_box; mpp = self.mpp
        sel = np.nonzero((bx[:, 3] >= y0) & (bx[:, 2] < y1))[0]
        slope = 0.5 * mpp / STEP_M           # valley sides rise 1 m in 2 m
        for k in sel:
            x0, ya, x1, yb, s0, s1, w0, w1, f0, f1, b0, b1, kind = self.segs[k]
            R = self.seg_r[k] if kind == 0 else 0.5 * max(w0, w1) + 10.0 / mpp
            cx0 = int(max(0, np.floor(min(x0, x1) - R))); cx1 = int(min(self.W, np.ceil(max(x0, x1) + R) + 1))
            cy0 = int(max(y0, np.floor(min(ya, yb) - R))); cy1 = int(min(y1, np.ceil(max(ya, yb) + R) + 1))
            if cx0 >= cx1 or cy0 >= cy1:
                continue
            X = np.arange(cx0, cx1, dtype=np.float64)[None, :]; Y = np.arange(cy0, cy1, dtype=np.float64)[:, None]
            dx, dy = x1 - x0, yb - ya; L2 = dx * dx + dy * dy
            t = np.clip(((X - x0) * dx + (Y - ya) * dy) / L2, 0, 1) if L2 > 0 else np.zeros((cy1 - cy0, cx1 - cx0))
            d = np.hypot(X - (x0 + t * dx), Y - (ya + t * dy)).astype(np.float32)
            sf = (s0 + t * (s1 - s0)).astype(np.float32); half = np.maximum(0.5 * (w0 + t * (w1 - w0)), 0.5).astype(np.float32)
            sl = (slice(cy0 - y0, cy1 - y0), slice(cx0, cx1))
            near = np.clip(1.0 - (d - half) / (10.0 / mpp + half), 0, 1)
            if kind != 0:                                       # an oxbow
                inside = d <= half
                if kind == 1:
                    ox[sl] |= inside
                    oxh[sl] = np.minimum(oxh[sl], np.where(inside, sf - 0.6 * (1 - (d / half) ** 2), np.inf))
                else:
                    # a silted loop: a shallow swale easing out to the floodplain, no edge
                    rr = 1.6 * half
                    scar[sl] |= d <= 0.8 * half
                    oxh[sl] = np.minimum(oxh[sl], np.where(d <= rr, sf + 0.7 + 0.35 * (d / rr) ** 2, np.inf))
                wetb[sl] = np.maximum(wetb[sl], 0.7 * near)
                continue
            fpw = (f0 + t * (f1 - f0)).astype(np.float32); bf = (b0 + t * (b1 - b0)).astype(np.float32)
            fpw = fpw * (1.0 + 0.3 * vnoise(X * (mpp / 120.0), Y * (mpp / 120.0), 77)).astype(np.float32)
            cr = dx * (Y - ya) - dy * (X - x0)
            inner = (cr * bf) > 0
            bb = 0.3 * np.clip((np.abs(bf) - 0.25) / 0.75, 0, 1)   # the bar's share of the channel, tight bends only
            edge = np.where(inner, half * (1 - bb), half)       # the water's edge
            inside = d <= edge
            onbar = inner & ~inside & (d <= half * (1 + 0.15 * bb)) & (bb > 0.03)
            riv[sl] |= inside; bar[sl] |= onbar; corr[sl] |= d <= half + fpw
            wetb[sl] = np.maximum(wetb[sl], near)
            # scroll bars: ridges and swales parallel to the inner bank, out across the point bar
            sw = np.abs(bf) * np.minimum(fpw, 3.0 * half)
            zone = inner & (d > half) & (d < half + sw)
            sp = np.maximum(8.0 / mpp, 0.7 * half)
            val = np.cos(2 * np.pi * (d - half) / sp) * np.clip(1.0 - (d - half) / np.maximum(sw, 1e-3), 0, 1)
            cur = scroll[sl]; scroll[sl] = np.where(zone & (np.abs(val) > np.abs(cur)), val, cur)
            depth = 1.0 + 2.0 * half * mpp / 12.0
            q = np.where(inner, d / np.maximum(edge, 0.5), d / half)
            bed[sl] = np.minimum(bed[sl], np.where(inside, sf - depth * (1 - q * q * 0.6), np.inf))
            barh[sl] = np.minimum(barh[sl], np.where(onbar, sf + 0.25 + 0.5 * np.clip((d - edge) / np.maximum(half * bb, 0.5), 0, 1), np.inf))
            lev[sl] = np.minimum(lev[sl], np.where(inside, sf + 0.8, np.inf))
            # the valley side eases up out of the floodplain (no scarp drawn along its edge)
            fw = np.maximum(6.0 / mpp, 0.3 * fpw)
            prof[sl] = np.minimum(prof[sl], sf + 1.0 + fw * np.logaddexp(0.0, (d - half - fpw) / fw) * slope)
            wgt[sl] = np.maximum(wgt[sl], smoothstep(R, R - 30.0 / mpp, d))
        h = h - wgt * np.maximum(0, h - prof)
        riv &= ~water; bar &= ~water & ~riv
        ox &= ~water & ~riv; scar &= ~water & ~riv & ~ox
        h = np.where(bar, np.minimum(h, barh), h)
        h = np.where(np.isfinite(oxh) & ~water & ~riv, np.minimum(h, oxh), h)   # loops and their swales
        h = np.where(riv, lev if level else np.minimum(h, bed), h)
        return h, riv, bar, corr, {'ox': ox, 'scar': scar, 'wet': wetb, 'scroll': scroll}

    def _village(self, xs, ys, shape):
        """The village map's pixels in this band, and its river's."""
        if self.village is None:
            return np.zeros(shape, bool), np.zeros(shape, bool)
        bx, by, inside = self.village.blocks(np.broadcast_to(xs, shape), np.broadcast_to(ys, shape), self.s, self.origin)
        return inside, inside & self.village.river[by, bx]

    def band(self, y0, y1):
        C, s, mpp = self.C, self.s, self.mpp
        ys = np.arange(y0, y1, dtype=np.float64)[:, None]
        xs = np.arange(self.W, dtype=np.float64)[None, :]
        shape = (y1 - y0, self.W)
        ym, xm = np.broadcast_to((ys + 0.5) * mpp, shape), np.broadcast_to((xs + 0.5) * mpp, shape)
        du, dv = WARP(xm, ym)
        u = (xs + 0.5) / s - 0.5 + du; v = (ys + 0.5) / s - 0.5 + dv
        iu = np.clip(np.rint(u).astype(np.int64), 0, C.w - 1); iv = np.clip(np.rint(v).astype(np.int64), 0, C.h - 1)
        painted = np.isin(C.id_rgb[vote(C.lab, u, v)], [DEEP, SHALLOW])
        S = C.S[iv, iu]; near = ~np.isnan(S); Sv = np.where(near, S, SEA)
        if self.E is None:
            # ---- the erosion's input
            h = catmull_rom(C.Hf, u, v)
            amp = bilinear(C.amp, u, v)
            n = fbm(xm, ym, 5, (288.0, 144.0, 72.0, 36.0, 18.0, 9.0))
            r = fbm(xm, ym, 6, (360.0, 180.0, 90.0, 45.0, 22.0), ridged=True)
            mtn = np.clip((amp - 5.0) / 8.0, 0, 1)
            h = h + amp * ((1 - mtn) * n + mtn * (r - 0.1))
            water = painted
            # outlets a little below their level, so valleys can reach under it (inlets, lake arms)
            vin, vriv = self._village(xs, ys, shape)
            water = water & ~vin
            h = np.where(water, np.minimum(h, Sv - 1.5), np.maximum(h, SEA + 0.4))
            h, riv, _, _, _ = self._rivers(h, water, y0, y1, level=True)
            if vin.any():
                lev = self.village.level + 0.8
                h = np.where(vin & riv & ~vriv, np.maximum(h, lev + 0.2), h)
                riv = np.where(vin, vriv, riv); h = np.where(vriv, lev, h)
            kmul = bilinear(C.kmul, u, v)
            return {'h': h, 'riv': riv, 'fixed': (water | riv).astype(np.uint8), 'kmul': kmul}
        # ---- the output
        e = self.s / self.es
        ex = (xs + 0.5) / e - 0.5; ey = (ys + 0.5) / e - 0.5
        exb, eyb = np.broadcast_to(ex, shape), np.broadcast_to(ey, shape)
        h = catmull_rom(self.E, exb, eyb)
        amp = bilinear(C.amp, u, v)
        h = h + 0.12 * amp * fbm(xm, ym, 9, (6.0, 3.0))
        sand = bilinear(C.sand, u, v)
        sd = sand > 0.01
        if sd.any():
            wu, wv = bilinear(C.wind[0], u, v), bilinear(C.wind[1], u, v)
            wn = np.maximum(np.hypot(wu, wv), 1e-6); wu, wv = wu / wn, wv / wn
            d =np.zeros_like(h); d[sd] = dunes(xm[sd], ym[sd], wu[sd], wv[sd])
            h = h + sand * d
        band = C.coastband[iv, iu] & near
        tpi = bilinear(self.tpi, exb, eyb)
        hs = catmull_rom(self.Es, exb, eyb)
        tpiL = bilinear(self.tpiL, exb, eyb)
        gys, gxs = np.gradient(hs * np.float32(STEP_M), mpp)
        gs = np.hypot(gxs, gys)                            # the smoothed ground's slope (m/m)
        rw = np.clip((amp - 3.0) / 6.0, 0, 1)              # relief: rias and fjords only on high coasts
        # the shore's wiggle: fractal (each octave's amplitude ~ wavelength^0.8, dimension
        # ~1.2), its fine octaves only on rough coasts (rocky ~1.3, sandy ones near 1:
        # long smooth arcs), and never moving a low coast more than ~30 m off its line
        rough = np.clip(0.15 + rw + gs / 0.3, 0.15, 1.0)
        coastn = np.zeros_like(h); norm = 0.0
        for k, lam in enumerate((240.0, 120.0, 60.0, 30.0, 15.0, 7.5, 3.75)):
            a_ = (lam / 240.0) ** 0.8; norm += a_ if lam > 30 else 0.0
            nk = vnoise(xm / lam + 17.3 * k, ym / lam - 9.1 * k, 41 + 101 * k)
            coastn += np.float32(a_) * nk * (rough if lam <= 30 else 1.0)
        coastn = 1.8 * coastn / np.float32(norm)
        coastn *= np.minimum(1.0, gs / STEP_M * 30.0 / 1.8)
        # the sea in the valleys (rias, fjords where the relief is deep), ridges as headlands
        water = np.where(band, hs + coastn + 0.9 * rw * tpiL < Sv, painted)
        # tarns and basin lakes: hollows the erosion left more than ~3 m deep
        hol = bilinear(self.hollow, exb, eyb)
        water = water | (hol - 0.8 * coastn > TARN_DEPTH)
        # the detailed village map: nothing but its own river is water in it
        vin, vriv = self._village(xs, ys, shape)
        water = water & ~vin; painted = painted & ~vin
        # the rivers first (against the painted water only): their floodplains stay dry
        # unless painted as water, so a river past a lake doesn't fray into it
        h, riv, bar, corr, ex = self._rivers(h, painted, y0, y1)
        if vin.any():
            lev = self.village.level
            h = np.where(vin & riv & ~vriv, np.maximum(h, lev + 1.0), h)      # where the line cut, not the map
            riv = np.where(vin, vriv, riv); bar = bar & ~vin
            h = np.where(vriv, np.minimum(h, lev - 0.8), h)
        water = water & (painted | ~corr | ((rw > 0.5) & (hs < Sv - 0.3)))
        riv &= ~water; bar &= ~water
        riv |= ex['ox'] & ~water & ~vin                 # oxbow lakes: still water, river-coloured
        dry = ~water & ~riv & ~bar
        h = np.where(water, np.minimum(h, Sv - 0.6), h)
        h = np.where(dry & near & ~band, np.maximum(h, Sv + 0.6), h)
        h = np.where(dry, np.maximum(h, np.where(band, Sv, SEA) + 0.4), h)
        # creeks: where the eroded drainage gathers enough water
        la = bilinear(self.logA, exb, eyb)
        creek = (la > CREEK_LOG_A) & ~water & ~riv & ~bar & (sand < 0.5)
        h = np.where(creek, h - 0.8, h)
        riv = riv | creek
        # wetness for the biomes: the drainage, plus a riparian band along every river
        # (gallery woods, reeds), the oxbow scars, and the scroll bars' swales and ridges
        las = bilinear(self.wetS, exb, eyb)
        las = las + 1.5 * (1.6 * ex['wet'] + 1.2 * ex['scar'] + 0.8 * ex['scroll'])
        comp = classify(C, self, u, v, iu, iv, xm, ym, h, las, tpi, water, band, Sv)
        # beaches where a beach was painted: as wide as the shore is gentle and open to the
        # prevailing wind (onshore: wide, with dunes; lee shores narrow or none), fading
        # out along the shore with the painting, and giving way inland through a band of
        # dune patches rather than at a line; and the rivers' point bars
        if np.any(band):
            wu, wv = bilinear(C.wind[0], u, v), bilinear(C.wind[1], u, v)
            wn = np.maximum(np.hypot(wu, wv), 1e-6)
            gsn = np.maximum(gs, 1e-6)
            expo = np.clip(0.5 + 0.6 * (wu * gxs + wv * gys) / (wn * gsn), 0, 1)
            bP = bilinear(C.P[C.beach_id], u, v) if C.beach_id < C.P.shape[0] else np.zeros_like(h)
            # bays keep their sand, headlands and islets lose it (a sliver in their lee);
            # along the shore it comes and goes over a few hundred metres and tapers out
            conc = smoothstep(0.15, 0.6, bilinear(C.landfrac, u, v))
            bw = ((0.4 + 1.4 * expo) * np.clip(1.0 - gs / 0.3, 0, 1) * smoothstep(0.02, 0.6, bP)
                  * (0.2 + 0.8 * conc)
                  * np.clip(0.75 + 0.6 * fbm(xm, ym, 47, (400.0, 200.0, 100.0, 50.0)), 0.0, 1.5))
            above = hs - Sv
            tz = (above - bw) / (0.8 * bw + 0.6)
            pn = patch_noise(xm + 731.0, ym - 377.0)
            beach = band & ~water & ~corr & (bw > 0.15) & ((above < bw) | ((tz > 0) & (tz < 1) & (pn > tz)))
        else:
            beach = np.zeros_like(band)
        comp = np.where(beach | bar, C.beach_id, comp)
        base = vote(C.base_lab, u, v)
        base = np.where(C.id_layer[comp] == L_BASE, comp, base)
        return {'h': h, 'riv': riv & ~water, 'comp': comp, 'base': base}

    def run(self, rows=None, margin=2):
        rows = rows or max(self.s, (132 // self.s) * self.s)
        t0 = time.time()
        for y0 in range(0, self.H, rows):
            y1 = min(self.H, y0 + rows)
            a0, a1 = max(0, y0 - margin), min(self.H, y1 + margin)
            out = self.band(a0, a1)
            cut = slice(y0 - a0, y0 - a0 + (y1 - y0))
            self.height[y0:y1] = out['h'][cut]; self.is_river[y0:y1] = out['riv'][cut]
            if self.E is None:
                self.fixed[y0:y1] = out['fixed'][cut]; self.kmul[y0:y1] = out['kmul'][cut]
            else:
                self.comp[y0:y1] = out['comp'][cut]; self.base[y0:y1] = out['base'][cut]
            if (y0 // rows) % 8 == 0:
                print(f'  rows {y1}/{self.H}  {time.time() - t0:.0f} s', flush=True)


TARN_DEPTH = 3.5           # steps under a hollow's spill level that make it a lake
CREEK_LOG_A = 5.7          # creeks where the drainage area passes 0.5 km^2
DUNE_HEADING = np.deg2rad(70.0)   # the wind's heading where the winds layer has no arrows
DUNE_DIRS = 16                    # fixed headings, blended by the local wind (no squeezed crests)


def dunes1(xm, ym, heading):
    """Barchanoid ridges across one heading: crests about 12 m apart, up to a metre
    high, broken into crescents by a slow warp, with flat interdune floors."""
    cx, cy = np.cos(heading), np.sin(heading)
    along = xm * cx + ym * cy; across = -xm * cy + ym * cx
    phase = along / 12.0 + 0.9 * vnoise(across / 40.0, along / 60.0, 81) + 0.4 * vnoise(xm / 15.0, ym / 15.0, 82)
    f = phase - np.floor(phase)
    ridge = np.where(f < 0.7, f / 0.7, (1 - f) / 0.3)       # gentle windward, steep lee
    size = 0.5 + 0.5 * vnoise(across / 90.0, along / 90.0, 83)
    return (np.maximum(0.0, ridge - 0.35) / 0.65 * size * (1.0 / STEP_M)).astype(np.float32)


def dunes(xm, ym, wu, wv):
    """Dunes across the local wind (wu, wv: where it blows toward): the fixed-heading
    patterns near it, weighted by cos^8 of the angle between."""
    out = np.zeros(np.shape(xm), np.float32); wsum = np.zeros_like(out)
    for k in range(DUNE_DIRS):
        a = 2 * np.pi * k / DUNE_DIRS
        c = np.maximum(0.0, wu * np.cos(a) + wv * np.sin(a)) ** 8
        sel = c > 0.02
        if sel.any():
            out[sel] += c[sel] * dunes1(xm[sel], ym[sel], a); wsum[sel] += c[sel]
    return out / np.maximum(wsum, 1e-6)


ECOTONE = 2.6     # how far classes interfinger across a painted border (score units)


def ecotone_noise(xm, ym):
    """Two noise fields for the classifier's texture: warped, so borders come out as
    lobes, groves and clearings over 50-150 m instead of one clean contour; strong
    middle octaves (~25-50 m patches), nothing under ~10 m (no speckle)."""
    wx = xm + 35.0 * vnoise(xm / 90.0, ym / 90.0, 33) + 12.0 * vnoise(xm / 30.0, ym / 30.0, 35)
    wy = ym + 35.0 * vnoise(xm / 90.0 + 4.1, ym / 90.0 - 2.7, 34) + 12.0 * vnoise(xm / 30.0 - 1.3, ym / 30.0, 36)
    out = []
    for seed in (31, 32):
        t = np.zeros(np.shape(xm), np.float32); norm = 0.0
        for k, (lam, a) in enumerate(((200.0, 1.0), (100.0, 0.85), (50.0, 0.75), (25.0, 0.55), (12.0, 0.3))):
            t += np.float32(a) * vnoise(wx / lam + 17.3 * k, wy / lam - 9.1 * k, seed + 101 * k); norm += a
        out.append(t / np.float32(norm) * np.float32(1.6))
    return out


ECOTONE_BAND = 2.2   # score margin over which the runner-up still shows as clumps


def patch_noise(xm, ym):
    """Clumpy [0, 1]-ish noise, 10-40 m blobs with ragged edges, mostly 0."""
    wx = xm + 8.0 * vnoise(xm / 20.0, ym / 20.0, 37); wy = ym + 8.0 * vnoise(xm / 20.0 + 3.3, ym / 20.0, 38)
    n = (vnoise(wx / 40.0, wy / 40.0, 39) + 0.6 * vnoise(wx / 18.0, wy / 18.0, 40)
         + 0.3 * vnoise(wx / 9.0, wy / 9.0, 41)) / 1.9
    return np.clip(n * 1.8, 0, 1)


def classify(C, F, u, v, iu, iv, xm, ym, h, la, tpi, water, band, Sv):
    """Each pixel's composite id: the best of the 3 x 3 painted pixels round its warped
    spot, by membership (painted nearness), height against that class's local mean,
    the class's taste for slope and wetness, and a little texture."""
    gy, gx = np.gradient(h * np.float32(STEP_M), F.mpp)
    slope = np.clip(np.hypot(gx, gy) / 0.35, 0, 2.5)
    wet = np.clip((la - 3.0) / 1.5, -1.0, 1.5)
    pos = np.clip(tpi / 2.0, -2.0, 2.0)                 # ridge (+) / valley (-), 2 steps a unit
    n1, n2 = ecotone_noise(xm, ym)
    x0 = np.clip(np.floor(u).astype(np.int64), 0, C.w - 1); x1 = np.clip(x0 + 1, 0, C.w - 1)
    y0 = np.clip(np.floor(v).astype(np.int64), 0, C.h - 1); y1 = np.clip(y0 + 1, 0, C.h - 1)
    tu = np.clip(u - np.floor(u), 0, 1).astype(np.float32); tv = np.clip(v - np.floor(v), 0, 1).astype(np.float32)
    w00, w10, w01, w11 = (1 - tu) * (1 - tv), tu * (1 - tv), (1 - tu) * tv, tu * tv

    def bil(G, L):
        return G[L, y0, x0] * w00 + G[L, y0, x1] * w10 + G[L, y1, x0] * w01 + G[L, y1, x1] * w11

    best = np.where(water, C.lab_water[iv, iu], C.lab_land[iv, iu])
    bests = np.full(h.shape, -np.inf, np.float32)
    sec2 = np.full(h.shape, -1, np.int64); sc2 = np.full(h.shape, -np.inf, np.float32)
    for cy, cx in ((y0, x0), (y0, x1), (y1, x0), (y1, x1)):
        for k in range(C.cand_land.shape[0]):
            L = np.where(water, C.cand_water[k, cy, cx], C.cand_land[k, cy, cx]).astype(np.int64)
            ok = L >= 0; L = np.maximum(L, 0)
            sc = (0.8 * np.log(bil(C.P, L) + 0.003) - np.abs(h - bil(C.M, L)) / C.sig_h
                  + 1.5 * (C.pw[L] * wet + C.ps[L] * slope + C.pt[L] * pos)
                  + ECOTONE * (n1 * C.ncos[L] + n2 * C.nsin[L]) * np.where(water, 0.2, 1.0))
            sc = np.where(ok & ~C.is_beach[L], sc, -np.inf).astype(np.float32)
            same = L == best
            top = ~same & (sc > bests)
            sec = ~same & ~top & (sc > sc2)
            sec2 = np.where(top, best, np.where(sec, L, sec2)); sc2 = np.where(top, bests, np.where(sec, sc, sc2))
            best = np.where(top, L, best); bests = np.where(top | same, np.maximum(bests, sc), bests)
    # the transition: near a border (the runner-up close behind) clumps of the runner-up,
    # dense at the border and thinning out over ECOTONE_BAND score units: groves,
    # clearings, outliers, the way one cover gives way to another
    q = patch_noise(xm, ym)
    flip = ~water & (sec2 >= 0) & np.isfinite(sc2) & np.isfinite(bests) & (bests - np.where(np.isfinite(sc2), sc2, 0) < ECOTONE_BAND * q)
    return np.where(flip, sec2, best)


# ---------------------------------------------------------------- layer output
def bgra_of(rgb_key_arr, on):
    out = np.zeros(rgb_key_arr.shape + (4,), np.uint8)
    out[..., 0] = rgb_key_arr & 255; out[..., 1] = (rgb_key_arr >> 8) & 255; out[..., 2] = (rgb_key_arr >> 16) & 255
    out[..., 3] = np.where(on, 255, 0)
    out[~on] = 0
    return out


def build_layers(C, F, src_layers, scale, rows=1024):
    """(see below)"""
    return _build_layers(C, F, src_layers, scale, rows)


def settlements_layer(src, scale, village, origin):
    """The Settlements layer, nearest-pixel, with the village map's roads, buildings,
    trees and fences in place of its settlement's blob."""
    out = np.repeat(np.repeat(src, scale, 0), scale, 1)
    if village is None:
        return out
    X0, Y0, bs = village.box(scale, origin)
    H, W = out.shape[:2]
    ya, yb = max(0, int(np.floor(Y0))), min(H, int(np.ceil(Y0 + village.bh * bs)))
    xa, xb = max(0, int(np.floor(X0))), min(W, int(np.ceil(X0 + village.bw * bs)))
    if ya >= yb or xa >= xb:
        return out
    # the blob(s) of the settlement under the map go
    on = src[..., 3] > 0
    lab, n = components(on)
    sx0, sy0 = int(np.floor(X0 / scale)) - 1, int(np.floor(Y0 / scale)) - 1
    sx1, sy1 = int(np.ceil((X0 + village.bw * bs) / scale)) + 1, int(np.ceil((Y0 + village.bh * bs) / scale)) + 1
    under = np.unique(lab[max(0, sy0):max(0, sy1), max(0, sx0):max(0, sx1)])
    blob = np.isin(lab, under[under > 0])
    out[np.repeat(np.repeat(blob, scale, 0), scale, 1)] = 0
    ys = np.arange(ya, yb, dtype=np.float64)[:, None]; xs = np.arange(xa, xb, dtype=np.float64)[None, :]
    shape = (yb - ya, xb - xa)
    bx, by, inside = village.blocks(np.broadcast_to(xs, shape), np.broadcast_to(ys, shape), scale, origin)
    f = inside & village.feature[by, bx]
    col = village.colour[by, bx]
    reg = out[ya:yb, xa:xb]
    reg[inside] = 0
    reg[f, 0], reg[f, 1], reg[f, 2], reg[f, 3] = col[f, 2], col[f, 1], col[f, 0], 255
    return out


def _build_layers(C, F, src_layers, scale, rows=1024):
    """layer_fn(i) for write_pdn_like, each layer filled in bands of rows (a pixel of
    margin each side for the neighbour tests) so the peak stays small."""
    H, W = F.H, F.W
    id_rgb = C.id_rgb.astype(np.int32)

    def rgb_of(y0, y1):
        return id_rgb[F.comp[y0:y1]]

    def water_of(y0, y1):
        wide = np.isin(rgb_of(y0, y1), [DEEP, SHALLOW])
        return wide | F.is_river[y0:y1], wide

    def banded(fn):
        out = np.zeros((H, W, 4), np.uint8)
        for y0 in range(0, H, rows):
            y1 = min(H, y0 + rows); a0, a1 = max(0, y0 - 1), min(H, y1 + 1)
            out[y0:y1] = fn(a0, a1)[y0 - a0:y0 - a0 + (y1 - y0)]
        return out

    def base_band(y0, y1):
        k = np.where(F.is_river[y0:y1], SHALLOW, id_rgb[F.base[y0:y1]])
        return bgra_of(k, np.ones(k.shape, bool))

    def overlay_band(li):
        def fn(y0, y1):
            on = (C.id_layer[F.comp[y0:y1]] == li) & ~F.is_river[y0:y1]
            return bgra_of(rgb_of(y0, y1), on)
        return fn

    def shade_of(y0, y1):
        hm = F.height[y0:y1] * np.float32(STEP_M); mpp = CHUNK_M / scale
        gy, gx = np.gradient(hm, mpp) if y1 - y0 > 1 else (np.zeros_like(hm), np.gradient(hm, mpp, axis=1))
        gx *= 1.5; gy *= 1.5
        L = np.array([-1.0, -1.0, 1.4]); L /= np.linalg.norm(L)
        lam = (-gx * L[0] - gy * L[1] + L[2]) / np.sqrt(gx * gx + gy * gy + 1)
        return np.clip(255.0 * lam / L[2], 76, 255).astype(np.uint8)

    def relief_band(y0, y1):
        g = shade_of(y0, y1); on = ~water_of(y0, y1)[0]
        out = np.zeros(g.shape + (4,), np.uint8)
        for c in range(3):
            out[..., c] = np.where(on, g, 0)
        out[..., 3] = np.where(on, 255, 0)
        return out

    def contour_band(y0, y1):
        m = np.clip(np.rint(F.height[y0:y1]), 0, 255).astype(np.float32) * STEP_M - 20.0
        levels = np.array([10, 20, 30, 50, 100, 150, 200, 250, 300], np.float32)
        band = np.searchsorted(levels, m, side='right')
        water, wide = water_of(y0, y1)
        up = np.zeros(m.shape, bool); coast = np.zeros(m.shape, bool)
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            up |= band > neighbours(band, dy, dx, 0)
            coast |= neighbours(wide, dy, dx, False)
        coast &= ~water
        hi_level = levels[np.clip(band - 1, 0, len(levels) - 1)]
        out = np.zeros(m.shape + (4,), np.uint8)
        lowc = up & ~water & (hi_level < 50); highc = up & ~water & (hi_level >= 50)
        for mask, (r, g, b) in ((lowc, LOW_RGB), (highc, HIGH_RGB), (coast, COAST_RGB)):
            out[mask] = (b, g, r, 255)
        return out

    def height_band(y0, y1):
        h8 = np.clip(np.rint(F.height[y0:y1]), 0, 255).astype(np.uint8)
        out = np.empty(h8.shape + (4,), np.uint8)
        out[..., 0] = out[..., 1] = out[..., 2] = h8; out[..., 3] = 255
        return out

    def nearest(li):
        return np.repeat(np.repeat(src_layers[li], scale, 0), scale, 1)

    def smooth(li):
        L = src_layers[li]
        img = Image.fromarray(L[..., [2, 1, 0, 3]].copy(), 'RGBA').resize((W, H), Image.BILINEAR)
        a = np.asarray(img); return a[..., [2, 1, 0, 3]].copy()

    def layer_fn(i):
        print(f'  layer {i}', flush=True)
        if i == L_BASE:
            return banded(base_band)
        if i in L_PAINT:
            return np.zeros((H, W, 4), np.uint8)
        if i in COMPOSITE:
            return banded(overlay_band(i))
        if i == L_RELIEF:
            return banded(relief_band)
        if i == L_CONTOUR:
            return banded(contour_band)
        if i == L_HEIGHT:
            return banded(height_band)
        if i in L_REFS:
            return smooth(i)
        if i == L_SETTLE:
            return settlements_layer(src_layers[i], scale, F.village, F.origin)
        return nearest(i)

    def merged_rgb(y0, y1):
        k = np.where(F.is_river[y0:y1], SHALLOW, rgb_of(y0, y1))
        return np.stack([(k >> 16) & 255, (k >> 8) & 255, k & 255], -1).astype(np.uint8)

    def preview(step=4):
        """Biomes times the relief shading, a quarter the size."""
        parts = []
        for y0 in range(0, H, rows):
            y1 = min(H, y0 + rows); a0, a1 = max(0, y0 - 1), min(H, y1 + 1)
            g = shade_of(a0, a1)[y0 - a0:y0 - a0 + (y1 - y0)].astype(np.float32) / 255.0
            g = np.where(water_of(y0, y1)[1], 1.0, g)
            rgb = (merged_rgb(y0, y1).astype(np.float32) * g[..., None]).astype(np.uint8)
            parts.append(np.asarray(Image.fromarray(rgb).resize((W // step, (y1 - y0) // step), Image.BOX)))
        return np.vstack(parts)

    return layer_fn, merged_rgb, preview


REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
ERODE_EXE = os.path.join(REPO, 'build', 'erode', 'Release', 'erode.exe')


def erode_stage(C, scale, params, village=None, origin=(0.0, 0.0)):
    """The relief at half the output's resolution, eroded by tools/map/erode.
    Returns the eroded height (8-bit steps), log10 of its drainage area (m^2) and its scale."""
    import subprocess, tempfile
    if not os.path.exists(ERODE_EXE):
        src = os.path.join(os.path.dirname(__file__), 'erode')
        subprocess.run(['cmake', '-S', src, '-B', os.path.dirname(os.path.dirname(ERODE_EXE))], check=True)
        subprocess.run(['cmake', '--build', os.path.dirname(os.path.dirname(ERODE_EXE)), '--config', 'Release'], check=True)
    es = max(1, scale // 4)                    # 6 m cells: the smallest valleys tens of metres apart
    Fe = Fine(C, es, river_segments(C, es, village=village, origin=origin), village=village, origin=origin)
    Fe.run()
    tmp = tempfile.mkdtemp(prefix='erode_')
    fin, fout = os.path.join(tmp, 'in.bin'), os.path.join(tmp, 'out.bin')
    with open(fin, 'wb') as f:
        f.write(np.array([Fe.W, Fe.H], np.int32).tobytes()); f.write(np.array([Fe.mpp], np.float32).tobytes())
        f.write((Fe.height * np.float32(STEP_M)).astype(np.float32).tobytes())
        f.write(Fe.fixed.tobytes()); f.write(Fe.kmul.astype(np.float32).tobytes())
    W, H = Fe.W, Fe.H
    del Fe
    subprocess.run([ERODE_EXE, fin, fout] + params.split(','), check=True)
    with open(fout, 'rb') as f:
        w, h = np.frombuffer(f.read(8), np.int32)
        z = np.frombuffer(f.read(4 * w * h), np.float32).reshape(h, w)
        A = np.frombuffer(f.read(4 * w * h), np.float32).reshape(h, w)
        D = np.frombuffer(f.read(4 * w * h), np.float32).reshape(h, w)
    os.remove(fin); os.remove(fout); os.rmdir(tmp)
    return ((z / np.float32(STEP_M)).astype(np.float32), np.log10(np.maximum(A, 1.0)).astype(np.float32),
            (D / np.float32(STEP_M)).astype(np.float32), es)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=r'B:\Game Development\Boxblade\Maps\Envearas Terrain Master.pdn')
    ap.add_argument('--out')
    ap.add_argument('--scale', type=int, default=12)
    ap.add_argument('--erode', default='60,0.03,0.45,0.01,0.15,12',
                    help='erosion: iterations,K,m,diffusion,restore,radius (cells)')
    ap.add_argument('--crop', help='x0,y0,x1,y1 in source pixels: a test run of part of the map, PNGs only')
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(a.src), f'{a.scale}x')
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    w, h, names, layers = read_pdn(a.src)
    if a.crop:
        x0, y0, x1, y1 = map(int, a.crop.split(','))
        layers = [L[y0:y1, x0:x1].copy() for L in layers]
    print(f'read {w} x {h}, {len(layers)} layers: {names}')
    legend = os.path.join(os.path.dirname(a.src), 'envearas_biome_legend.json')
    C = Coarse(layers, legend)
    print(f'coarse: {len(C.ids)} biome ids, {int(C.river.sum())} river px in {len(C.chains)} chains, '
          f'{C.lakes} lakes  ({time.time() - t0:.0f} s)')
    vpath = os.path.join(os.path.dirname(a.src), VILLAGE_MAP)
    village = Village(vpath, VILLAGE_AT) if os.path.exists(vpath) else None
    origin = (float(x0), float(y0)) if a.crop else (0.0, 0.0)
    E, logA, hollow, es = erode_stage(C, a.scale, a.erode, village, origin)
    print(f'eroded  ({time.time() - t0:.0f} s)')
    segs = river_segments(C, a.scale, E, es, logA, village, origin)
    print(f'{len(segs)} river segments')
    F = Fine(C, a.scale, segs, E, logA, es, hollow, village, origin)
    del E, logA, hollow
    F.run()
    layer_fn, merged_rgb, preview = build_layers(C, F, layers, a.scale)
    print('writing images', flush=True)
    Image.fromarray(merged_rgb(0, F.H)).save(os.path.join(out, 'Biomes (merged).png'), compress_level=3)
    Image.fromarray(np.clip(np.rint(F.height), 0, 255).astype(np.uint8)).save(os.path.join(out, 'Height 8-bit.png'), compress_level=3)
    Image.fromarray(np.clip(np.rint(F.height * 257.0), 0, 65535).astype(np.uint16)).save(os.path.join(out, 'Height 16-bit.png'), compress_level=3)
    prev = Image.fromarray(preview())
    prev.save(os.path.join(out, 'Preview.png'))
    thumb = np.asarray(prev.resize((256, max(1, round(256 * F.H / F.W))), Image.BOX))
    if a.crop:   # a test: the settlements too, to check stamps
        Image.fromarray(layer_fn(L_SETTLE)[..., [2, 1, 0, 3]].copy(), 'RGBA').save(os.path.join(out, 'Settlements.png'))
    else:
        name = os.path.join(out, f'Envearas Terrain Master {a.scale}x.pdn')
        print('writing', name, flush=True)
        write_pdn_like(a.src, name, F.W, F.H, layer_fn, thumb)
    print(f'done in {time.time() - t0:.0f} s -> {out}')


if __name__ == '__main__':
    main()
