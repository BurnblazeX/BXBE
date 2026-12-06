r"""Highport's scale mockup: reads the user's plan (Maps\Regions M9-O10.pdn, a pixel a
block, north up) and writes levels/highport_mockup.bxz from the blocks there are.

    python highport_mockup.py [--src <plan.pdn>] [--out <level.bxz>]

Heights come from the background's district colours (lower city 0, uptown 6, the keep
10); the drawing layer gives the walls and towers (grey), roads, buildings and piers.
The sea is left empty. Buildings are hollow with a door: houses, the tavern, the
mansion and the customs house two storeys, the slums and shops one, the cathedral
tall. The gates, the stairs up to uptown and the keep are cut by hand (GATES below),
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
ROAD, PIER, OLIVE, TAN, BLACK = (48, 48, 48), (76, 43, 22), (123, 93, 9), (185, 169, 146), (0, 0, 0)
FIELD, GARDEN, BM_YARD, MANSION, CUSTOMS = (86, 147, 60), (38, 127, 0), (127, 106, 0), (96, 0, 0), (76, 14, 14)
BM_BLDG = [(127, 0, 0), (32, 32, 32), (24, 24, 24)]
STALLS, SHOPS = [(255, 216, 0), (0, 38, 255)], [(255, 127, 127), (255, 178, 127)]
GREYS = [(128, 128, 128), (136, 136, 136), (160, 160, 160), (192, 192, 192), (203, 203, 203)]
GATE_LINE, LIGHT_RED, WHITE, HOUSE_FILL = (64, 64, 64), (196, 0, 0), (240, 240, 240), (203, 203, 203)
BARBICAN = (358, 404, 394, 418)       # the yard between the gates (px0, pz0, px1, pz1): paved
GARRISON = (328, 345, 349, 366)       # holes in here are the garrison, wall height, not towers
WALL_UP, WALL_IN, TOWER_UP = 7, 3, 10  # wall top over the land: by the sea, inside; towers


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

    road, pier, olive, tan, black = (is_(dr, c) for c in (ROAD, PIER, OLIVE, TAN, BLACK))
    field, garden, bm_yard, mansion = (is_(dr, c) for c in (FIELD, GARDEN, BM_YARD, MANSION))
    customs_px = is_(dr, CUSTOMS)
    bm_bldg, stalls, shops = any_of(dr, BM_BLDG), any_of(dr, STALLS), any_of(dr, SHOPS)
    grey, gate_line = any_of(dr, GREYS), is_(dr, GATE_LINE)
    zz, xx = np.mgrid[0:Z, 0:X]

    # the lighthouse: round the red ring
    rz, rx = np.nonzero(is_(dr, LIGHT_RED)); lcz, lcx = rz.mean(), rx.mean()
    light = drawn & ((zz - lcz) ** 2 + (xx - lcx) ** 2 <= 4.6 ** 2)
    # the plaza's fountain: the white away from the lighthouse
    wz, wx = np.nonzero(is_(dr, WHITE) & ~light); fcz, fcx = wz.mean(), wx.mean()
    fdist = np.sqrt((zz - fcz) ** 2 + (xx - fcx) ** 2)
    fountain = (fdist <= 3.6) & (grey | is_(dr, WHITE))
    plaza = road & (fdist <= 11)
    # house interiors: light grey next to a house's olive border
    hl, hn = label(is_(dr, HOUSE_FILL), 8)
    house_fill = np.zeros((Z, X), bool); near_olive = dilate(olive, 1, cross=False)
    for i in range(1, hn + 1):
        m = hl == i
        if m.sum() <= 40 and (m & near_olive).any(): house_fill |= m
    grey &= ~(house_fill | fountain | light)
    gate_line &= ~light

    # walls and towers: the grey lines, with the small spaces they close filled
    struct_ = grey | gate_line
    hl, hn = label(~struct_, 4)
    tower = light.copy(); thin = np.zeros((Z, X), bool); garrison = np.zeros((Z, X), bool)
    gx0, gz0, gx1, gz1 = GARRISON
    for i in range(1, hn + 1):
        m = hl == i
        ys, xs = np.nonzero(m)
        if m.sum() > 260 or ys.min() == 0 or xs.min() == 0 or ys.max() == Z - 1 or xs.max() == X - 1: continue
        cz, cx = ys.mean() + PZ0, xs.mean() + PX0
        if gx0 <= cx <= gx1 and gz0 <= cz <= gz1: garrison |= m
        elif min(np.ptp(ys), np.ptp(xs)) + 1 >= 5: tower |= m
        else: thin |= m
    tower = (dilate(tower, 1) & (struct_ | tower)) | tower
    garrison = (dilate(garrison, 1) & struct_) | garrison
    walls = (struct_ | thin) & ~tower & ~garrison
    building_any = olive | house_fill | tan | black | mansion | customs_px | bm_bldg | stalls | shops
    open_ = ~(road | pier | building_any | field | garden | bm_yard | fountain | tower | garrison)
    walls |= dilate(walls, 1) & open_ & ~light   # a line a block wide -> three
    solid = walls | tower | garrison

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
    bx0, bz0, bx1, bz1 = BARBICAN
    in_barbican = (xx + PX0 >= bx0) & (xx + PX0 <= bx1) & (zz + PZ0 >= bz0) & (zz + PZ0 <= bz1)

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
            if plaza[z, x] or fountain[z, x]: t = marble
            elif road[z, x] or (pier[z, x] and not water[z, x]) or in_barbican[z, x]: t = pillar
            elif bm_yard[z, x]: t = wood
            elif h >= 10: t = pillar
            else: t = grass
            column(z, x, BOTTOM, h - 1, stoneB); column(z, x, h, h, t)
            if fountain[z, x]: column(z, x, h + 1, h + (2 if is_(dr, WHITE)[z, x] else 1), marble)

    # the lighthouse's lantern: glass round the top, a cap over it
    for z, x in zip(*np.nonzero(light)):
        edge = not all(light[z + dz, x + dx] for dz, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)))
        B[x, z, yi(15):yi(17) + 1] = 0
        if edge: column(z, x, 15, 16, glass)
        column(z, x, 17, 17, iron)

    # buildings: hollow, a door onto a road
    door_to = road | plaza | in_barbican | (pier & ~water) | bm_yard
    count = {}

    def building(m, kind, wall, roof, floor, storeys):
        ys, xs = np.nonzero(m)
        hb = int(ground[m].max())
        if min(np.ptp(ys), np.ptp(xs)) + 1 < 4:  # too small to go in: a solid stall
            for z, x in zip(ys, xs): column(z, x, BOTTOM, hb - 1, stoneB); column(z, x, hb, hb + 1, wall)
            count[kind] = count.get(kind, 0) + 1
            return
        wall_top = {1: hb + 2, 2: hb + 5, 3: hb + 8}[storeys]
        out4 = lambda z, x: [(z + dz, x + dx) for dz, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))
                             if not (0 <= z + dz < Z and 0 <= x + dx < X) or not m[z + dz, x + dx]]
        perim = []
        for z, x in zip(ys, xs):
            column(z, x, BOTTOM, hb - 1, stoneB); column(z, x, hb, hb, floor)
            o = out4(z, x)
            if o:
                column(z, x, hb + 1, wall_top, wall); perim.append((z, x, o))
            elif storeys == 2: column(z, x, hb + 3, hb + 3, floor)
            column(z, x, wall_top + 1, wall_top + 1, roof)
        cz, cx = ys.mean(), xs.mean()
        best = None
        for z, x, o in perim:
            if len(o) != 1: continue  # a corner
            oz, ox = o[0]
            if not (0 <= oz < Z and 0 <= ox < X): continue
            score = (0 if door_to[oz, ox] else 1000) + (0 if not solid[oz, ox] else 5000) + abs(z - cz) + abs(x - cx)
            if best is None or score < best[0]: best = (score, z, x)
        if best: B[best[2], best[1], yi(hb + 1):yi(hb + 2) + 1] = 0
        count[kind] = count.get(kind, 0) + 1

    tan_slum = np.zeros((Z, X), bool)
    tl, tn = label(tan, 8)
    for i in range(1, tn + 1):
        if ((tl == i) & near_olive).any(): tan_slum |= tl == i
    hl, hn = label(olive | house_fill | tan_slum, 8)
    for i in range(1, hn + 1):
        m = hl == i
        if (m & tan_slum).any(): building(m, 'slum house', wood, bark, wood, 1)
        else: building(m, 'house', wood, bark, wood, 2)
    hl, hn = label(black | (tan & ~tan_slum) | mansion, 8)
    for i in range(1, hn + 1):
        m = hl == i
        if (m & mansion).any(): building(m, 'mansion', marble, iron, wood, 2)
        elif (m & tan).any(): building(m, 'tavern', wood, bark, wood, 2)
        else: building(m, 'cathedral', pillar, iron, marble, 3)
    ys, xs = np.nonzero(customs_px)
    cm = np.zeros((Z, X), bool); cm[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    building(cm & ~solid, 'customs house', marble, iron, wood, 2)
    for msk, kind, wall, storeys in ((bm_bldg, 'black market', stoneB, 1), (shops, 'shop', wood, 1), (stalls, 'stall', wood, 1)):
        hl, hn = label(msk, 8)
        for i in range(1, hn + 1): building(hl == i, kind, wall, bark, wood, storeys)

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
    cut(373, 396, 376, 407, 0, 3)              # the inner gate
    cut(373, 413, 376, 431, 0, 4)              # the outer gate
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

    rz, rx = np.nonzero(road & (fdist > 4) & (fdist < 7)); k = np.argmax(rz)
    spawns = {'start': surface(375, 436), 'plaza': surface(int(rx[k]) + PX0, int(rz[k]) + PZ0),
              'harbour': surface(410, 360), 'uptown': surface(364, 322), 'keep': surface(352, 245)}

    # pack: gzip('BXZ\0', u32 header length, header, chunks of runs)
    head = {'format': 'boxblade-level', 'version': 4,
            'zone': {'name': 'highport_mockup', 'bounds': [0, X - 1, 0, Z - 1], 'seaLevel': None},
            'spawns': spawns, 'exits': [], 'models': [],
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
    print('spawns:', spawns)


if __name__ == '__main__':
    main()
