r"""Highport's scale mockup: reads the user's plan (Maps\Regions M9-O10.pdn, a pixel a
block, north up) and writes levels/highport_mockup.bxz from the blocks there are.

    python highport_mockup.py [--src <plan.pdn>] [--out <level.bxz>]

Heights come from the background's district colours (lower city 0, uptown 6, the keep
10); the drawing layer gives the walls and towers (grey), roads, buildings and piers.
The sea is left empty. A building is a coloured outline and what it closes in (or a
patch of one colour), hollow with a door: most two storeys, the slums, the ropewalk
and the market halls one, the cathedral tall; stone, marble or wood by kind
(KINDS). Trees are model rows. The gates, the stairs up to uptown and the keep are cut by hand (GATES below),
in plan pixels, so they need moving if the plan moves.
"""
import argparse, gzip, json, os, struct, sys
from collections import deque
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdn import read_pdn

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = r'B:\Game Development\Boxblade\Maps\Regions M9-O10.pdn'
OUT = os.path.normpath(os.path.join(HERE, '..', '..', 'levels', 'highport_mockup.bxz'))
PX0, PZ0, PX1, PZ1 = 305, 205, 445, 440  # plan pixels kept, inclusive; x = px - PX0, z = pz - PZ0
YMIN, HEIGHT, CS, BOTTOM = -8, 48, 12, -2  # the chunk shape; ground starts at BOTTOM

# background (district) colours -> ground height in blocks
DISTRICT_H = {(96, 32, 0): 10, (112, 48, 0): 6}
WATER = [(33, 47, 112), (7, 20, 88)]
# drawing colours
ROAD, LANE, PIER, BLACK, TAN = (48, 48, 48), (32, 32, 32), (76, 43, 22), (0, 0, 0), (185, 169, 146)
GREYS = [(128, 128, 128), (136, 136, 136), (160, 160, 160), (192, 192, 192), (203, 203, 203)]
GATE_LINE, TOWER_FILL, LIGHT_RED, STATUE, WELL = (64, 64, 64), (96, 96, 96), (196, 0, 0), (216, 216, 216), (29, 96, 203)
GREENS = [(86, 147, 60), (38, 127, 0), (30, 82, 25), (37, 149, 50)]   # the field, gardens, trees
TREE, VERGE = (37, 149, 50), (134, 147,119)                          # a tree's middle; the lane by the ropewalk
OLIVE = lambda c: c[0] == 123 and c[1] == 93                          # house borders (123, 93, 6-12)
CUSTOMS = [(45, 27, 27), (76, 14, 14)]                               # the customs house's pattern
BARBICAN = (358, 404, 394, 418)       # the yard between the gates (px0, pz0, px1, pz1)
GARRISON = (328, 345, 349, 366)       # dark grey or holes in here are the garrison, wall height, not towers
WALL_UP, WALL_IN, TOWER_UP = 7, 3, 10  # wall top over the land: by the sea, inside; towers
# kind -> walls, roof, floor, storeys (a hall's two storeys are one tall room)
KINDS = {'house': ('woodPlanks', 'oakBark', 'woodPlanks', 2), 'slum house': ('woodPlanks', 'oakBark', 'woodPlanks', 1),
         'shop': ('woodPlanks', 'oakBark', 'woodPlanks', 2), 'tavern': ('woodPlanks', 'oakBark', 'woodPlanks', 2),
         'ropewalk': ('woodPlanks', 'oakBark', 'woodPlanks', 1), 'market hall': ('woodPlanks', 'oakBark', 'stoneBricks', 1),
         'warehouse': ('stoneBricks', 'oakBark', 'woodPlanks', 2), 'black market': ('stoneBricks', 'oakBark', 'woodPlanks', 1),
         'stone building': ('stoneBricks', 'ironPlate', 'woodPlanks', 2), 'clergy house': ('stoneBricks', 'ironPlate', 'woodPlanks', 2),
         'barracks': ('stoneBricks', 'ironPlate', 'woodPlanks', 2), 'naval hall': ('stoneBricks', 'ironPlate', 'woodPlanks', 2),
         'chapel': ('stonePillar', 'ironPlate', 'marble', 2), 'cathedral': ('stonePillar', 'ironPlate', 'marble', 3),
         'mansion': ('marble', 'ironPlate', 'woodPlanks', 2), 'customs house': ('marble', 'ironPlate', 'woodPlanks', 2)}
HALLS = {'warehouse', 'chapel'}


def is_(a, c):
    return (a == c).all(-1)


def any_of(a, cs):
    m = np.zeros(a.shape[:2], bool)
    for c in cs: m |= is_(a, c)
    return m


def label(mask, conn=4):
    """Connected components: a label image (0 none) and the count."""
    lab = np.zeros(mask.shape, np.int32); n = 0
    nb = [(1, 0), (-1, 0), (0, 1), (0, -1)] + ([(1, 1), (1, -1), (-1, 1), (-1, -1)] if conn == 8 else [])
    H, W = mask.shape
    for y, x in zip(*np.nonzero(mask)):
        if lab[y, x]: continue
        n += 1; lab[y, x] = n; q = deque([(y, x)])
        while q:
            cy, cx = q.popleft()
            for dy, dx in nb:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not lab[ny, nx]:
                    lab[ny, nx] = n; q.append((ny, nx))
    return lab, n


def dilate(m, r=1, cross=True):
    o = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if cross and abs(dy) + abs(dx) > r: continue
            o |= np.roll(np.roll(m, dy, 0), dx, 1)
    return o


def window_max(a, r):
    o = a.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            o = np.maximum(o, np.roll(np.roll(a, dy, 0), dx, 1))
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=SRC); ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    _, _, names, layers = read_pdn(a.src)
    sl = (slice(PZ0, PZ1 + 1), slice(PX0, PX1 + 1))
    bg = layers[0][..., [2, 1, 0]].astype(int)[sl]
    dr = layers[1][..., [2, 1, 0]].astype(int)[sl]
    drawn = layers[1][..., 3][sl] > 0
    dr[~drawn] = -1
    Z, X = bg.shape[:2]
    P = lambda px, pz: (pz - PZ0, px - PX0)  # plan pixel -> array index (z, x)

    water = any_of(bg, WATER) & ~(drawn & ~any_of(dr, WATER) & ~is_(dr, PIER))  # drawn ground over the sea: reclaimed
    ground = np.zeros((Z, X), int)
    for c, hgt in DISTRICT_H.items(): ground[is_(bg, c)] = hgt

    cols = {tuple(int(v) for v in c) for c in np.unique(dr[drawn], axis=0)}
    road, pier, black, tan = (is_(dr, c) for c in (ROAD, PIER, BLACK, TAN))
    lane_px, verge, well, statue_px = is_(dr, LANE), is_(dr, VERGE), is_(dr, WELL), is_(dr, STATUE)
    greens, tower_fill = any_of(dr, GREENS), is_(dr, TOWER_FILL)
    grey, gate_line = any_of(dr, GREYS), is_(dr, GATE_LINE)
    zz, xx = np.mgrid[0:Z, 0:X]
    bx0, bz0, bx1, bz1 = BARBICAN
    in_barbican = (xx + PX0 >= bx0) & (xx + PX0 <= bx1) & (zz + PZ0 >= bz0) & (zz + PZ0 <= bz1)

    # the lighthouse: round the red ring
    rz, rx = np.nonzero(is_(dr, LIGHT_RED)); lcz, lcx = rz.mean(), rx.mean()
    light = drawn & ((zz - lcz) ** 2 + (xx - lcx) ** 2 <= 4.6 ** 2)
    # the statue past the inner gate, its grey ring the plinth; the wells and their rings
    sz, sx = np.nonzero(statue_px); scz, scx = sz.mean(), sx.mean()
    sdist = np.sqrt((zz - scz) ** 2 + (xx - scx) ** 2)
    statue = statue_px | ((sdist <= 3.6) & grey)
    plaza = road & (sdist <= 11)
    wl, wn = label(well, 8); well_ring = np.zeros((Z, X), bool)
    for i in range(1, wn + 1):
        wz, wx = np.nonzero(wl == i)
        well_ring |= grey & ((zz - wz.mean()) ** 2 + (xx - wx.mean()) ** 2 <= 2.3 ** 2)
    path = tan & in_barbican                           # the cart track between the gates
    unbuilt = road | greens | verge | well | well_ring | statue | path | light | ~drawn
    content = drawn & ~unbuilt                          # what a building can be made of
    outline_ok = content & ~grey & ~gate_line           # walls never outline a building

    # buildings: an outline and what it closes in, smallest first, so a lane round houses isn't one
    bid = np.zeros((Z, X), np.int32); binfo = {}       # id -> (outline colour, its pixels)
    def claim(m, col):
        k = len(binfo) + 1; bid[m] = k; binfo[k] = col
    ys, xs = np.nonzero(any_of(dr, CUSTOMS))
    cm = np.zeros((Z, X), bool); cm[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    claim(cm, 'customs')
    cands = []
    for c in cols:
        cl, cn = label(outline_ok & is_(dr, c), 4)
        for i in range(1, cn + 1):
            m = cl == i; ys, xs = np.nonzero(m)
            z0, z1, x0, x1 = max(ys.min() - 1, 0), min(ys.max() + 2, Z), max(xs.min() - 1, 0), min(xs.max() + 2, X)
            cands.append(((z1 - z0) * (x1 - x0), c, m, (z0, z1, x0, x1)))
    cands.sort(key=lambda t: t[0])
    for _, c, m, (z0, z1, x0, x1) in cands:
        if (bid[m] > 0).any(): continue
        sub = ~m[z0:z1, x0:x1]; hl, hn = label(sub, 4)
        edge = set(hl[0]) | set(hl[-1]) | set(hl[:, 0]) | set(hl[:, -1])
        holes = np.zeros((Z, X), bool)
        holes[z0:z1, x0:x1] = (hl > 0) & ~np.isin(hl, list(edge))
        inner = holes & content & (bid == 0)
        if not inner.any(): continue
        claim(m | inner, c)
    # what's left of the buildings' colours: a patch a building, outlines and slivers merged into
    # the neighbour they touch most
    rest = content & (bid == 0) & ~grey & ~gate_line & ~tower_fill & ~lane_px & ~pier
    for c in cols:
        cl, cn = label(rest & is_(dr, c), 4)
        for i in range(1, cn + 1): claim(cl == i, c)
    nb4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
    for _ in range(3):
        for k in sorted(binfo, key=lambda k: (bid == k).sum()):
            m = bid == k; n = m.sum()
            if n == 0 or binfo[k] == 'customs': continue
            core = m.copy()
            for dz, dx in nb4: core &= np.roll(np.roll(m, dz, 0), dx, 1)
            if core.any() and n >= 12: continue
            touch = {}
            for dz, dx in nb4:
                o = np.roll(np.roll(bid, dz, 0), dx, 1)[m]
                for v in o[(o > 0) & (o != k)]: touch[v] = touch.get(v, 0) + 1
            if touch:
                to = max(touch, key=touch.get); bid[m] = to
    ids = [k for k in binfo if (bid == k).any()]
    building_any = bid > 0

    # walls and towers: the grey lines, with the small spaces they close filled
    grey &= ~building_any & ~statue & ~well_ring & ~light
    gate_line &= ~building_any & ~light
    tower_fill &= ~building_any
    struct_ = grey | gate_line | tower_fill
    hl, hn = label(~struct_, 4)
    tower = light.copy(); thin = np.zeros((Z, X), bool); garrison = np.zeros((Z, X), bool)
    gx0, gz0, gx1, gz1 = GARRISON
    in_gar = lambda m: gx0 <= np.nonzero(m)[1].mean() + PX0 <= gx1 and gz0 <= np.nonzero(m)[0].mean() + PZ0 <= gz1
    for i in range(1, hn + 1):
        m = hl == i
        ys, xs = np.nonzero(m)
        if m.sum() > 260 or ys.min() == 0 or xs.min() == 0 or ys.max() == Z - 1 or xs.max() == X - 1: continue
        if (m & building_any).any(): continue
        if in_gar(m): garrison |= m
        elif min(np.ptp(ys), np.ptp(xs)) + 1 >= 5: tower |= m
        else: thin |= m
    tl, tn = label(tower_fill, 4)                      # towers drawn filled
    for i in range(1, tn + 1):
        m = tl == i
        if in_gar(m): garrison |= m
        else: tower |= m
    tower = (dilate(tower, 1) & (struct_ | tower) & ~garrison) | tower
    garrison = (dilate(garrison, 1) & struct_) | garrison
    walls = (struct_ | thin) & ~tower & ~garrison
    open_ = ~(road | lane_px | pier | building_any | greens | verge | statue | well | well_ring | path | tower | garrison)
    walls |= dilate(walls, 1) & open_ & ~light   # a line a block wide -> three
    solid = walls | tower | garrison
    road = (road | lane_px) & ~building_any

    land_h = np.where(water, -99, ground)
    max_h = window_max(land_h, 3)
    near_sea = dilate(water & ~pier, 2, cross=False)
    top = np.full((Z, X), -99, int)
    top[walls | garrison] = (max_h + np.where(near_sea, WALL_UP, WALL_IN))[walls | garrison]
    top[garrison] = (max_h + WALL_UP)[garrison]
    top[tower] = (max_h + TOWER_UP)[tower]
    top[light] = 17

    # blocks: x, z, y -> palette index
    palette = [None]; pidx = {}

    def P_(row):
        k = json.dumps(row)
        if k not in pidx: pidx[k] = len(palette); palette.append(row)
        return pidx[k]

    full = lambda m: P_([[m]])
    steps = lambda m, f: P_([[m, 'steps', f]])
    B = np.zeros((X, Z, HEIGHT), np.uint16)
    yi = lambda y: y - YMIN

    def column(z, x, lo, hi, idx):
        if hi >= lo: B[x, z, yi(lo):yi(hi) + 1] = idx

    stoneB, pillar, marble, grass, wood, bark, iron, glass = (full(m) for m in (
        'stoneBricks', 'stonePillar', 'marble', 'grass', 'woodPlanks', 'oakBark', 'ironPlate', 'glass'))

    # ground everywhere on land, and the structures
    for z in range(Z):
        for x in range(X):
            if solid[z, x]:
                keep = max_h[z, x] >= 10
                column(z, x, BOTTOM, top[z, x], marble if keep and not light[z, x] else pillar if light[z, x] else stoneB)
                continue
            if pier[z, x] and water[z, x]:
                column(z, x, 0, 0, wood); continue
            if water[z, x]: continue
            h = ground[z, x]
            if plaza[z, x] or statue[z, x] or well_ring[z, x]: t = marble
            elif road[z, x] or pier[z, x] or path[z, x] or verge[z, x]: t = pillar
            elif h >= 10: t = pillar
            else: t = grass
            column(z, x, BOTTOM, h - 1, stoneB); column(z, x, h, h, t)
            if statue_px[z, x]: column(z, x, h + 1, h + 1, marble)
            if well[z, x]: column(z, x, h + 1, h + 1, stoneB)
            if pier[z, x] and in_barbican[z, x]: column(z, x, h + 1, h + 1, bark)   # the yard's fences
    for z, x in zip(*np.nonzero(statue_px)):           # the statue on its plinth
        if all(statue_px[z + dz, x + dx] for dz, dx in nb4): column(z, x, ground[z, x] + 2, ground[z, x] + 4, pillar)

    # the lighthouse's lantern: glass round the top, a cap over it
    for z, x in zip(*np.nonzero(light)):
        edge = not all(light[z + dz, x + dx] for dz, dx in nb4)
        B[x, z, yi(15):yi(17) + 1] = 0
        if edge: column(z, x, 15, 16, glass)
        column(z, x, 17, 17, iron)

    # buildings: hollow, a door onto a road (else the grass)
    door_to = road | plaza | (pier & ~water) | path
    count = {}

    def building(m, kind, wall, roof, floor, storeys):
        ys, xs = np.nonzero(m)
        hb = int(ground[m].max())
        count[kind] = count.get(kind, 0) + 1
        if min(np.ptp(ys), np.ptp(xs)) + 1 < 4:  # too small to go in: a solid stall
            for z, x in zip(ys, xs): column(z, x, BOTTOM, hb - 1, stoneB); column(z, x, hb, hb + 1, wall)
            return
        wall_top = {1: hb + 2, 2: hb + 5, 3: hb + 8}[storeys]
        out4 = lambda z, x: [(z + dz, x + dx) for dz, dx in nb4
                             if not (0 <= z + dz < Z and 0 <= x + dx < X) or not m[z + dz, x + dx]]
        perim = []
        for z, x in zip(ys, xs):
            column(z, x, BOTTOM, hb - 1, stoneB); column(z, x, hb, hb, floor)
            o = out4(z, x)
            if o:
                column(z, x, hb + 1, wall_top, wall); perim.append((z, x, o))
            elif storeys == 2 and kind not in HALLS: column(z, x, hb + 3, hb + 3, floor)
            column(z, x, wall_top + 1, wall_top + 1, roof)
        cz, cx = ys.mean(), xs.mean()
        best = None
        for z, x, o in perim:
            if len(o) != 1: continue  # a corner
            oz, ox = o[0]
            if not (0 <= oz < Z and 0 <= ox < X): continue
            if building_any[oz, ox] or solid[oz, ox] or water[oz, ox]: continue
            score = (0 if door_to[oz, ox] else 1000) + abs(z - cz) + abs(x - cx)
            if best is None or score < best[0]: best = (score, z, x)
        if best: B[best[2], best[1], yi(hb + 1):yi(hb + 2) + 1] = 0

    def kind_of(k, m):
        oc = binfo[k]
        fills = {tuple(int(v) for v in c) for c in np.unique(dr[m], axis=0)}
        if oc == 'customs': return 'customs house'
        if oc == (127, 0, 0): return 'cathedral' if BLACK in fills else 'clergy house'
        if oc == BLACK:
            if (96, 0, 0) in fills: return 'mansion'
            if TAN in fills: return 'tavern'
            return 'chapel'
        if oc == (96, 32, 0): return 'naval hall' if np.nonzero(m)[0].mean() < 100 else 'barracks'
        if oc == (55, 137, 173): return 'ropewalk'
        if oc == (197, 234, 234) and (165, 138, 0) in fills: return 'warehouse'
        if oc == LANE and (127, 0, 0) in fills: return 'black market'
        if OLIVE(oc): return 'slum house' if TAN in fills and np.nonzero(m)[0].mean() > 185 else 'house'
        if oc in ((165, 138, 0), (192, 192, 208), (173, 134, 27)): return 'market hall'
        if oc in (TOWER_FILL, LANE, PIER, (0, 148, 255)): return 'stone building'
        return 'shop'

    for k in ids:
        m = bid == k
        kind = kind_of(k, m); w, r, f, n = KINDS[kind]
        building(m, kind, full(w), full(r), full(f), n)

    # trees: a model row on each dark green middle
    models = []
    tl, tn = label(is_(dr, TREE), 8)
    for i in range(1, tn + 1):
        tz, tx = np.nonzero(tl == i); z, x = int(round(tz.mean())), int(round(tx.mean()))
        models.append([f'tree_oak#{1000 + 37 * i}@300', x, int(ground[z, x]), z, 0])

    # by hand: the gates, the stairs to uptown and the keep
    def cut(px0, pz0, px1, pz1, floor, clear):
        """A passage: paved at floor, open clear blocks over it; what's above stays (a lintel)."""
        for pz in range(pz0, pz1 + 1):
            for px in range(px0, px1 + 1):
                z, x = P(px, pz)
                column(z, x, BOTTOM, floor - 1, stoneB); column(z, x, floor, floor, pillar)
                B[x, z, yi(floor + 1):yi(floor + clear) + 1] = 0

    up_xs = [px for px in range(355, 376) if road[P(px, 343)]]
    ux0, ux1 = min(up_xs), max(up_xs)
    cut(ux0, 326, ux1, 342, 6, 3)              # the uptown gate, 3 high
    for i, pz in enumerate(range(348, 342, -1)):  # stairs up to it, rising north
        for px in range(ux0, ux1 + 1):
            z, x = P(px, pz); h = i + 1
            B[x, z, :] = 0
            column(z, x, BOTTOM, h - 1, stoneB); B[x, z, yi(h)] = steps('stonePillar', 'N')
    gate_xs = [px for px in range(360, 395) if road[P(px, 397)]]
    gx0, gx1 = min(gate_xs), max(gate_xs)      # under the road north of the inner gate
    cut(gx0, 396, gx1, 407, 0, 3)              # the inner gate
    cut(gx0, 413, gx1, 431, 0, 4)              # the outer gate
    cut(410, 344, 411, 347, 0, 2)              # customs house to the quay
    cut(405, 355, 411, 356, 0, 2)              # two gates from the quay
    cut(405, 366, 411, 367, 0, 2)
    for pz in range(253, 258):                 # the keep's gate, facing uptown, and its steps
        row = [px for px in range(338, 368) if solid[P(px, pz)]]
        ex = max(row); wx = ex
        while solid[P(wx - 1, pz)]: wx -= 1
        cut(wx, pz, ex, pz, 10, 3)
        for k, h in enumerate((9, 8, 7)):
            z, x = P(ex + 1 + k, pz)
            B[x, z, :] = 0
            column(z, x, BOTTOM, h - 1, stoneB); B[x, z, yi(h)] = steps('stonePillar', 'W')

    # spawns: plan pixel -> the block stood on
    def surface(px, pz):
        z, x = P(px, pz)
        col = np.nonzero(B[x, z])[0]
        return [x, int(col.max()) + YMIN if len(col) else 0, z]

    rz, rx = np.nonzero(road & (sdist > 4) & (sdist < 7)); k = np.argmax(rz)
    spawns = {'start': surface(375, 436), 'plaza': surface(int(rx[k]) + PX0, int(rz[k]) + PZ0),
              'harbour': surface(410, 360), 'uptown': surface(364, 322), 'keep': surface(352, 245)}

    # pack: gzip('BXZ\0', u32 header length, header, chunks of runs)
    head = {'format': 'boxblade-level', 'version': 4,
            'zone': {'name': 'highport_mockup', 'bounds': [0, X - 1, 0, Z - 1], 'seaLevel': None},
            'spawns': spawns, 'exits': [], 'models': models,
            'chunk': {'size': CS, 'yMin': YMIN, 'height': HEIGHT}, 'palette': palette}
    hb = json.dumps(head, separators=(',', ':')).encode()
    out = bytearray(b'BXZ\0' + struct.pack('<I', len(hb)) + hb)
    nchunks = 0
    for cz in range((Z + CS - 1) // CS):
        for cx in range((X + CS - 1) // CS):
            c = np.zeros((HEIGHT, CS, CS), np.uint16)  # y, z, x: x fastest
            sub = B[cx * CS:(cx + 1) * CS, cz * CS:(cz + 1) * CS, :]
            c[:, :sub.shape[1], :sub.shape[0]] = sub.transpose(2, 1, 0)
            flat = c.ravel()
            if not flat.any(): continue
            change = np.nonzero(np.diff(flat))[0] + 1
            starts = np.concatenate(([0], change)); ends = np.concatenate((change, [flat.size]))
            runs = [(int(e - s), int(flat[s])) for s, e in zip(starts, ends)]
            out += struct.pack('<hhH', cx, cz, len(runs))
            for n, t in runs: out += struct.pack('<HH', n, t)
            nchunks += 1
    with open(a.out, 'wb') as f: f.write(gzip.compress(bytes(out)))
    print(f'{a.out}: {X} x {Z} blocks, {nchunks} chunks, {len(palette) - 1} kinds of block')
    print('built:', ', '.join(f'{n} {k}' for k, n in count.items()))
    print('spawns:', spawns, f'; {len(models)} trees')


if __name__ == '__main__':
    main()
