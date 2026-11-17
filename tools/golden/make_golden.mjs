// --- Golden data from WebBXB (plan §11: WebBXB is the reference until B4) ---
//
//   node tools/golden/make_golden.mjs <WebBXB checkout>
//
// Runs WebBXB's own code (js/core) and writes what BXBE's tests compare
// against into tests/golden/, and copies levels/ has not got yet into it. Rerun it
// when WebBXB changes; the tests then say what BXBE has to catch up on.
//
//   <zone>.raw        a level's file unpacked (the bytes inside the gzip)
//   <zone>.resave.raw the same level loaded into WebBXB's world and saved
//                     again - only when that differs from .raw
//   v1.json, v1.raw   a v1 level and its migration, packed
//   shapes.json       every part (shape, state, facing, Grid cell): its row,
//                     boxes, code, span, cells
//   legacy.json       every v1/v2 half block as parts
//   exits.json        validExit over good and broken exits
//   test_area.raw     WebBXB's test area (createTestArea 36 x 36), packed
//   ground.json       per zone, with no models placed: every standable
//                     cell's surface, edges and steps, column tops, points
//                     sampled on the test area's shapes, and A* paths
//   collision.json    the test area with model bounds dropped in: bodyFits,
//                     canCross and paths round them
//   faces.json        every drawn box's unburied faces, test area and dev_level
//   boxlight.json     the box light's masks, surface cells, sky and sun walks
//                     (core/boxlight.js), test area and dev_level
//   rng.json          hashes, seeds, streams and noise (core/rng.js)
//   movement.json     a character walking on the keys and along paths over
//                     the test area, frame by frame (game/movement.js)
//   smoke.json        cloud spells cast on dev_level and the test area, no
//                     models: every cube and its travel (core/smoke.js)
//   interior.json     the roof, walls and inside found from cells under a
//                     roof in dev_level and test_b (core/interior.js)
//   trees.json        oaks grown (core/treegen.js growTree, treeBoxes): the
//                     nodes, leaves, boxes and shown cells, with the leaf
//                     rules they were grown by
import { readFileSync, writeFileSync, mkdirSync, copyFileSync, readdirSync, existsSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const web = process.argv[2];
if (!web) {
  console.error('usage: node tools/golden/make_golden.mjs <WebBXB checkout>');
  process.exit(1);
}
const here = dirname(fileURLToPath(import.meta.url));
const bxbe = join(here, '..', '..');
const golden = join(bxbe, 'tests', 'golden');
const levels = join(bxbe, 'levels');
mkdirSync(golden, { recursive: true });
mkdirSync(levels, { recursive: true });

const load = p => import(pathToFileURL(join(web, p)).href);
const zone = await load('js/core/zone.js');
const world = await load('js/core/world.js');
const exits = await load('js/core/exits.js');
const { parseBBModel } = await load('js/core/bbmodel.js');
const { treeModel } = await load('js/core/models.js');

const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const json = (name, value) => writeFileSync(join(golden, name), JSON.stringify(value) + '\n');

// --- Levels ---
const objects = join(web, 'assets', 'objects');
const files = new Map(readdirSync(objects).filter(f => f.endsWith('.bbmodel')).map(f => {
  const n = f.replace('.bbmodel', '');
  return [n, parseBBModel(readFileSync(join(objects, f), 'utf8'), n)];
}));
const models = { get: n => files.get(n) || treeModel(n) };
for (const f of readdirSync(join(web, 'levels')).filter(f => f.endsWith('.bxz'))) {
  const name = f.replace('.bxz', '');
  // levels/ is BXBE's own now (its editor builds them): only missing zones are copied.
  if (!existsSync(join(levels, f))) copyFileSync(join(web, 'levels', f), join(levels, f));
  // The tests' copy, as WebBXB saved it.
  mkdirSync(join(golden, 'levels'), { recursive: true });
  copyFileSync(join(web, 'levels', f), join(golden, 'levels', f));
  const level = await zone.decodeZone(new Uint8Array(readFileSync(join(web, 'levels', f))));
  const raw = zone.packZone(level);
  writeFileSync(join(golden, `${name}.raw`), raw);
  world.World.clear();
  world.clearWorldModels();
  const missing = world.loadLevel(level, models, name);
  const resave = zone.packZone(world.serializeLevel());
  if (!same(raw, resave)) writeFileSync(join(golden, `${name}.resave.raw`), resave);
  console.log(`${name}: ${raw.length} bytes unpacked, ${world.World.size} blocks` +
              (missing.length ? `, models missing: ${missing.join(' ')}` : '') +
              (same(raw, resave) ? ', saves back the same' : ', SAVES BACK DIFFERENT (.resave.raw)'));
}
world.World.clear();
world.clearWorldModels();

// --- A v1 level, as zone.test.mjs builds it ---
const { Y_MIN, Y_MAX } = world;
const v1 = {
  format: zone.LEVEL_FORMAT, version: 1,
  blocks: [[0, 0, 0, 'grass'], [1, 0, 0, 'grass'], [-1, Y_MIN, -13, 'marble'], [30, Y_MAX, 5, 'grass', 'slope', 'S'],
           [5, 1, 5, 'marble', 'halfBottom', null, 'glass'], [2, 2, 2, 'glass', 'stairs', 'N'],
           [3, 2, 2, 'marble', 'halfVertical', 'S', 'grass'], [4, 2, 2, 'grass', 'halfSlopeHigh', 'W']],
  models: [['decor_chair', 0, 0, 0, 1]],
  zone: { name: 'test', bounds: [-20, 40, -20, 40], seaLevel: -2 },
  spawns: { start: [0, 1, 0], b: [3, 0, 3] },
  exits: [{ cells: [1, 1, 0, 1, 1, 0], target: 'b', spawn: 'start' }]
};
json('v1.json', v1);
writeFileSync(join(golden, 'v1.raw'), zone.packZone(zone.migrateLevel(v1, world.World.shape)));

// --- Shapes ---
const shapes = [];
for (const shape of Object.keys(world.BLOCK_SHAPES)) {
  for (const state of world.shapeStates(shape)) {
    for (const facing of [null, 'N', 'E', 'S', 'W']) {
      for (let at = 0; at < 27; at++) {
        const block = world.newBlock('marble', shape, facing, state, at);
        const part = block;
        const q = v => Math.round(v * 36);
        // A part that leaves its tile has no code (the editor never makes one).
        const fits = world.partFits(part);
        shapes.push({
          in: [shape, state, facing, at],
          row: world.blockRows(block)[0],
          boxes: world.partBoxes(part).map(b => b.map(q)),
          fits,
          code: fits ? world.shapeCode(part) : null,
          codeBox: fits ? world.codeBox(world.shapeCode(part)).map(v => Math.round(v * 3)) : null,
          span: world.partSpan(part).map(q),
          cells: fits ? world.partCells(part) : null,
          slopeKind: world.isSlope(part) ? world.slopeKind(part) : -1
        });
      }
    }
  }
}
json('shapes.json', shapes);
// Glass takes only the one-box shapes.
json('glass_shapes.json', ['full', 'slab', 'pane', 'slope', 'steps'].map(s =>
  world.partBoxes(world.newBlock('glass', s, 'N')).map(b => b.map(v => Math.round(v * 36)))));

// --- v1/v2 halves as parts ---
const legacy = [];
for (const shape of [null, 'halfBottom', 'halfTop', 'halfVertical', 'middleVertical', 'slope', 'halfSlope',
                     'halfSlopeHigh', 'stairs', 'unknown']) {
  for (const facing of [null, 'N', 'E', 'S', 'W']) {
    for (const second of [null, 'glass']) {
      const tail = ['marble', shape, facing, second];
      legacy.push({ in: tail, parts: zone.legacyParts(tail) });
    }
  }
}
json('legacy.json', legacy);

// --- Exits ---
const exitCases = [
  { cells: [1, 2, 3, 4, 5, 6], target: 'b', spawn: 's' },
  { cells: [4, 5, 6, 1, 2, 3], target: 'b' },
  { cells: [1, 2, 3, 4, 5, 6], target: 'b', spawn: '' },
  { cells: [1, 2, 3, 4, 5], target: 'b' },
  { cells: [1, 2, 3, 4, 5, 6.5], target: 'b' },
  { cells: [1, 2, 3, 4, 5, 6], target: '' },
  { cells: [1, 2, 3, 4, 5, 6] },
  { target: 'b' },
  null
];
json('exits.json', exitCases.map(e => ({ in: e, out: exits.validExit(e) })));

// --- The ground: standing, steps, paths (world.js), with no models ---
//
// Models aren't placed in BXBE yet, so WebBXB is run without them too: its
// world then has no taken Grid cells, and everything stands as on bare blocks.
world.World.clear();
world.clearWorldModels();
world.createTestArea(36, 36);
writeFileSync(join(golden, 'test_area.raw'), zone.packZone(world.serializeLevel()));
const testArea = zone.unpackZone(zone.packZone(world.serializeLevel()));

let seed = 12345;
const rand = n => { seed = (Math.imul(seed, 1103515245) + 12345) >>> 0; return (seed >>> 8) % n; };
const pathFlat = p => p.flatMap(n => [n.x, n.y, n.z]);
// N, then E, S, W, as world.js FACINGS has them: (dx, dz).
const DIRS = [[0, -1], [1, 0], [0, 1], [-1, 0]];

function groundOf(name, level, full) {
  world.World.clear();
  world.clearWorldModels();
  world.loadLevel(level, new Map(), name);
  const cells = [], columns = new Map();
  let i = 0;
  for (const [key] of world.World) {
    const [x, y, z] = key.split(',').map(Number);
    if (!columns.has(`${x},${z}`)) columns.set(`${x},${z}`, [x, z, world.getColumnTop(x, z)]);
    if (!world.isStandable(x, y, z)) continue;
    if (!full && i++ % 7) continue;
    cells.push({
      c: [x, y, z],
      s: world.surfaceLevel(x, y, z),
      h: world.surfaceHeight(x, y, z),
      e: DIRS.map(([dx, dz]) => world.edgeLevel(x, y, z, dx, dz)),
      n: DIRS.map(([dx, dz]) => world.stepLevel(x, y, z, x + dx, z + dz))
    });
  }
  const cols = [...columns.values()];
  const tops = full ? cols : cols.filter((_, k) => k % 7 === 0);
  // Paths between standable cells, four ways and eight.
  const stand = cells.map(c => c.c);
  const paths = [];
  for (let k = 0; k < 40; k++) {
    const a = stand[rand(stand.length)], b = stand[rand(stand.length)];
    const diag = k % 2 === 1;
    const p = world.findPath({ x: a[0], y: a[1], z: a[2] }, { x: b[0], y: b[1], z: b[2] }, diag);
    paths.push({ from: a, to: b, diag, path: pathFlat(p) });
  }
  return { name, cells, tops, paths };
}

// Points over the test area's shapes (everything but the plain ground).
function samples() {
  world.World.clear();
  world.clearWorldModels();
  world.loadLevel(testArea, new Map(), 'test_area');
  const F = [0, 0.25, 0.5, 0.75, 1], I = [0.125, 0.375, 0.625, 0.875];
  const out = [];
  for (const [key, block] of world.World) {
    const [x, y, z] = key.split(',').map(Number);
    if (y === 0 && block.materialId === 'grass' && !block.shape && !block.more) continue;
    const at = [], nature = [];
    for (const fx of F) for (const fz of F) {
      at.push(world.surfaceLevelAt(x, y, z, fx, fz));
      nature.push(world.natureLevelAt(x, y, z, fx, fz));
    }
    let solid = '', clear = '';
    for (const fx of I) for (const fy of I) for (const fz of I) {
      const w = [(x + fx - 0.5) * 1.5, (y + fy - 0.5) * 1.5, (z + fz - 0.5) * 1.5];
      solid += world.isSolidAt(...w) ? '1' : '0';
      clear += world.isSolidAt(...w, 0.1) ? '1' : '0';
    }
    out.push({ c: [x, y, z], at, nature, solid, clear });
  }
  // The ground under points round standable cells, stepping off them.
  const ground = [];
  for (const [key] of world.World) {
    const [x, y, z] = key.split(',').map(Number);
    if (!world.isStandable(x, y, z) || rand(4)) continue;
    for (const ox of [-0.6, -0.3, 0, 0.3, 0.6]) for (const oz of [-0.6, 0, 0.6]) {
      ground.push([x, y, z, ox, oz, world.groundHeightAt({ x, y, z }, (x + ox) * 1.5, (z + oz) * 1.5)]);
    }
  }
  return { points: out, ground };
}

const ground = {
  zones: [groundOf('test_area', testArea, true), groundOf('dev_level', zone.unpackZone(readFileSync(join(golden, 'dev_level.raw'))), true),
          groundOf('test_b', zone.unpackZone(readFileSync(join(golden, 'test_b.raw'))), false)],
  ...samples()
};
json('ground.json', ground);

// --- Collision on the Grid: model bounds (world texels, 12 a block) dropped in ---
//
// A fence along the east edge of tile (10, 0, 8), a crate over tile (12, 0,
// 12), a post on the corner of four tiles, and a bar 1.25 m up over tile
// (5, 0, 3): inside a 1.5 m body, so it blocks too.
const bounds = [
  { min: [10 * 12 + 4, 6, 8 * 12 - 6], max: [10 * 12 + 6, 18, 8 * 12 + 6] },
  { min: [12 * 12 - 6, 6, 12 * 12 - 6], max: [12 * 12 + 6, 18, 12 * 12 + 6] },
  { min: [15 * 12 + 4, 6, 6 * 12 + 4], max: [15 * 12 + 8, 30, 6 * 12 + 8] },
  { min: [5 * 12 - 6, 16, 3 * 12 - 6], max: [5 * 12 + 6, 18, 3 * 12 + 6] }
];
world.World.clear();
world.clearWorldModels();
world.loadLevel(testArea, new Map(), 'test_area');
world.WorldModels.push({ bounds });
const fits = [];
for (let x = 2; x <= 17; x++) for (let z = 1; z <= 14; z++) {
  for (const [ox, oz] of [[0, 0], [0.4, 0], [-0.4, 0], [0, 0.4], [0, -0.4], [0.45, 0.45]]) {
    const wx = (x + ox) * 1.5, wz = (z + oz) * 1.5;
    fits.push([wx, wz, world.bodyFits(wx, world.surfaceHeight(x, 0, z), wz) ? 1 : 0]);
  }
}
const crosses = [];
for (let x = 2; x <= 17; x++) for (let z = 1; z <= 14; z++) {
  for (const [dx, dz] of [[1, 0], [0, 1], [1, 1], [1, -1]]) {
    crosses.push([x, z, dx, dz, world.canCross({ x, y: 0, z }, { x: x + dx, y: 0, z: z + dz }) ? 1 : 0]);
  }
}
const around = [];
for (const [a, b] of [[[8, 0, 8], [13, 0, 8]], [[11, 0, 10], [13, 0, 14]], [[14, 0, 5], [17, 0, 8]], [[5, 0, 1], [5, 0, 5]]]) {
  for (const diag of [false, true]) {
    around.push({ from: a, to: b, diag, path: pathFlat(world.findPath({ x: a[0], y: a[1], z: a[2] }, { x: b[0], y: b[1], z: b[2] }, diag)) });
  }
}
json('collision.json', { bounds, cells: [...world.gridSolidCells()].sort(), fits, crosses, paths: around });
world.World.clear();
world.clearWorldModels();

// --- Buried faces (world.js exposedFaceMask, as render.js asks it) ---
{
  // render.js drawnBoxes: a part's boxes, a slope its span.
  const drawn = part => {
    if (!world.isSlope(part)) return world.partBoxes(part);
    const [lo, hi] = world.partSpan(part);
    return [[0, 1, lo, hi, 0, 1]];
  };
  const masks = {};
  for (const [name, level] of [['test_area', testArea], ['dev_level', zone.unpackZone(readFileSync(join(golden, 'dev_level.raw')))]]) {
    world.World.clear();
    world.clearWorldModels();
    world.loadLevel(level, new Map(), name);
    const hiding = new Map();
    const boxesAt = (x, y, z) => {
      const key = `${x},${y},${z}`;
      let b = hiding.get(key);
      if (!b) hiding.set(key, b = world.opaqueBoxes(world.World.get(key)));
      return b;
    };
    const rows = [];
    for (const [key, block] of world.World) {
      const [x, y, z] = key.split(',').map(Number);
      world.tileParts(block).forEach(part => {
        for (const box of drawn(part)) rows.push([x, y, z, world.exposedFaceMask(x, y, z, box, world.isSlope(part), boxesAt)]);
      });
    }
    masks[name] = rows;
  }
  json('faces.json', masks);
}
world.World.clear();
world.clearWorldModels();

// --- Box light (core/boxlight.js), no models, glass untinted ---
{
  const bl = await load('js/core/boxlight.js');
  const suns = [[0, 1, 0], [0.5, 0.7071067811865476, 0.5], [-0.8, 0.35, 0.3], [0.2, 0.15, -0.9]];
  const out = {};
  for (const [name, level] of [['test_area', testArea], ['dev_level', zone.unpackZone(readFileSync(join(golden, 'dev_level.raw')))]]) {
    world.World.clear();
    world.clearWorldModels();
    world.loadLevel(level, new Map(), name);
    const region = bl.boxLightRegion(world.World, []);
    const masks = bl.buildBoxMasks(region, world.World, () => null, []);
    const { cells, top } = bl.buildBoxCells(region, masks);
    const list = [...cells];
    const unit = d => { const l = Math.hypot(...d); return d.map(v => v / l); };
    out[name] = {
      lo: region.lo, size: region.size, top,
      // Per block: solid and glass masks, only the blocks with any.
      masks: [...Array(masks.data.length / 3).keys()].filter(i => masks.data[3 * i] | masks.data[3 * i + 1])
        .map(i => [i, masks.data[3 * i], masks.data[3 * i + 1]]),
      // Packed x | y << 10 | z << 20, ascending: each as its step from the last.
      cells: list.map((v, i) => v - (i ? list[i - 1] : 0)),
      // Untinted, a walk lets all or nothing through: the sky as rays out of
      // 13, a base-14 digit a cell; the sun as bits, a hex digit for four cells
      // (cell 4k + i its bit i).
      sky: list.map(v => Math.round(bl.boxSky(region, masks, top, bl.unpackCell(v)) * bl.SKY_RAYS).toString(14)).join(''),
      suns: suns.map(unit),
      sun: suns.map(unit).map(d => {
        const lit = list.map(v => (bl.boxSun(region, masks, top, bl.unpackCell(v), d)[0] ? 1 : 0));
        let h = '';
        for (let i = 0; i < lit.length; i += 4) h += (lit[i] | (lit[i + 1] << 1) | (lit[i + 2] << 2) | (lit[i + 3] << 3)).toString(16);
        return h;
      })
    };
  }
  json('boxlight.json', out);
}
world.World.clear();
world.clearWorldModels();

// --- Seeded randomness ---
const rng = await load('js/core/rng.js');
{
  const mixIn = [0, 1, 2, 0xdeadbeef, 0xffffffff, 123456789, 0x80000000, 42];
  const strings = ['', 'a', 'village', 'Highport', 'Over the River', 'Hïghport', 'tree\u{1F333}'];
  const parts = [[1, 2], [2, 1], ['village', -3, 7], [0], [0, 0], [-1], [1], ['a'], [rng.hashString('a')],
                 [12345, 2, -1, 'scatter'], [0xffffffff, -2147483648, 'x', 'y']];
  const seeds = [' +007 ', '-0', '-4172', '9223372036854775807', '9223372036854775808', '-9223372036854775808',
                 '-9223372036854775809', '  Over the River ', '   ', 'BoxBlade', '7', '12a', '+', '00'];
  const r1 = rng.createRng(1);
  const r = rng.createRng('village', -3, 7);
  const calls = [];
  for (let i = 0; i < 40; i++) {
    calls.push(['u32', r.u32()], ['int6', r.int(6)], ['range', r.range(10, 20)], ['float', r.float()],
               ['chance', r.chance(0.3)], ['int32', r.int(4294967296)], ['int7', r.int(7)]);
  }
  const list = Array.from({ length: 10 }, (_, i) => i);
  r.shuffle(list);
  const weights = [{ weight: 1 }, { weight: 0 }, { weight: 3 }, { weight: 0.5 }];
  const picks = Array.from({ length: 30 }, () => weights.indexOf(r.weighted(weights)));
  const state = r.state();
  const resumed = rng.rngFromState(state);
  const noise = [], fbm = [];
  for (let x = -2; x <= 2; x += 0.35) for (let z = -1.5; z <= 1.5; z += 0.6) {
    noise.push([x, z, rng.valueNoise2(7, x, z)]);
    fbm.push([x, z, rng.fbm2(7, x * 3, z * 3)]);
  }
  json('rng.json', {
    version: rng.RNG_VERSION,
    mix: mixIn.map(v => [v, rng.mix32(v)]),
    strings: strings.map(t => [t, rng.hashString(t)]),
    hash: parts.map(p => [p, rng.hash32(...p)]),
    seeds: seeds.map(t => [t, rng.normaliseSeed(t), rng.normaliseSeed(t) === null ? null : rng.seedKey(t)]),
    first: Array.from({ length: 20 }, () => r1.u32()),
    calls, shuffled: list, picks, state, resumed: Array.from({ length: 5 }, () => resumed.u32()),
    noise, fbm
  });
}

// --- Characters moving (game/movement.js), with the model bounds in the way ---
const move = await load('js/game/movement.js');
{
  const scenario = (start, others, run) => {
    world.World.clear();
    world.clearWorldModels();
    world.loadLevel(testArea, new Map(), 'test_area');
    world.WorldModels.push({ bounds });
    for (const [id, x, z] of others) move.occupy({ id, gridPos: { x, y: 0, z } });
    const e = { id: 'p', gridPos: { x: start[0], y: start[1], z: start[2] } };
    move.occupy(e);
    const sprite = { position: move.getSpriteWorldPos(e.gridPos), userData: {},
                     material: { map: { repeat: { x: 1 }, offset: { x: 0 } } } };
    const frames = [];
    const record = f => frames.push([f, sprite.position.x, sprite.position.y, sprite.position.z,
                                     e.gridPos.x, e.gridPos.y, e.gridPos.z, sprite.material.map.repeat.x === -1 ? 1 : 0]);
    run(e, sprite, record);
    return frames;
  };
  const dt = 1 / 60;
  // Segments of a second each: the keys held and the camera's heading.
  const walks = [
    { start: [8, 0, 8], others: [['q', 12, 8]], segs: [[{ d: true }, 0], [{ d: true, s: true }, 0.3], [{ s: true }, 0], [{ a: true }, 1.2],
      [{ w: true, a: true }, 0], [{ w: true }, -0.7], [{ d: true, w: true }, 0], [{ d: true }, 0], [{ s: true }, 2.0], [{ a: true, s: true }, 0]] },
    { start: [24, 0, 29], others: [], segs: [[{ d: true }, 0], [{ d: true }, 0], [{ s: true, d: true }, 0], [{ w: true }, 0.4], [{ a: true }, 0]] },
    { start: [14, 0, 5], others: [], segs: [[{ d: true, s: true }, 0], [{ d: true }, 0], [{ s: true }, 0], [{ a: true, w: true }, 0]] }
  ];
  const walkRuns = walks.map(w => ({ start: w.start, others: w.others, segs: w.segs,
    frames: scenario(w.start, w.others, (e, sprite, record) => {
      let f = 0;
      for (const [keys, heading] of w.segs) {
        for (let i = 0; i < 60; i++, f++) {
          move.walk(e, sprite, keys, heading, dt);
          world.followGround(sprite, e.gridPos, dt);
          if (f % 5 === 0) record(f);
        }
      }
      record(f);
    }) }));
  const paths = [[[8, 0, 8], [30, 1, 30], false, 0.5], [[11, 0, 10], [13, 0, 14], true, 0], [[5, 0, 1], [5, 0, 5], false, 0]];
  const pathRuns = paths.map(([a, b, continuous, heading]) => ({ from: a, to: b, continuous, heading,
    frames: scenario(a, [], (e, sprite, record) => {
      const path = world.findPath(e.gridPos, { x: b[0], y: b[1], z: b[2] }, false);
      let f = 0;
      while (path.length && f < 3000) {
        move.followPath(e, sprite, path, move.WALK_SPEED, dt, heading, continuous);
        world.followGround(sprite, e.gridPos, dt);
        if (f % 5 === 0) record(f);
        f++;
      }
      record(f);
    }) }));
  json('movement.json', { speed: move.WALK_SPEED, walks: walkRuns, paths: pathRuns });
}
world.World.clear();
world.clearWorldModels();

// --- Cloud spells (core/smoke.js), no models ---
{
  const smoke = await load('js/core/smoke.js');
  // The ground at a column: its highest block with air over it.
  const groundAt = (x, z) => {
    for (let y = world.Y_MAX - 1; y >= world.Y_MIN; y--) if (world.getBlock(x, y, z) && !world.getBlock(x, y + 1, z)) return y;
    return null;
  };
  const out = {};
  const zones = [['dev_level', zone.unpackZone(readFileSync(join(golden, 'dev_level.raw'))),
                  // tile column, spell, level, a body's box (metres, or null), cast round case n's cloud (or null)
                  [[8, 8, 'fogCloud', 1, null, null], [14, 8, 'stinkingCloud', 3, [20.4, 0.75, 11.6, 21.1, 2.25, 12.4], null],
                   [16, 8, 'darkness', 2, null, 0], [20, 20, 'fogCloud', 3, null, null], [30, 14, 'cloudkill', 5, null, null]]],
                 ['test_area', testArea, [[10, 10, 'fogCloud', 1, null, null], [18, 26, 'incendiaryCloud', 8, null, null],
                                          [5, 3, 'fogCloud', 2, [7.1, 0.75, 4.1, 7.9, 2.25, 4.9], null]]]];
  for (const [name, level, casts] of zones) {
    world.World.clear();
    world.clearWorldModels();
    world.loadLevel(level, new Map(), name);
    const made = [];
    out[name] = casts.map(([x, z, spell, lvl, body, round]) => {
      const tile = { gx: x, gy: groundAt(x, z), gz: z };
      const blocked = body ? smoke.bodyCells(body) : null;
      const taken = round === null ? null : smoke.smokeCells(made[round]);
      const cloud = smoke.createSmokeCloud(tile, undefined, smoke.CLOUD_SPELLS[spell], lvl, undefined,
                                           { taken, blocked, models: [] });
      made.push(cloud);
      const r = v => (v === Infinity ? -1 : Math.round(v * 1e5) / 1e5);
      return { tile: [tile.gx, tile.gy, tile.gz], spell, level: lvl, body, round,
               radius: cloud.radius, volume: cloud.volume, candidates: cloud.candidates, gMax: r(cloud.gMax),
               box: cloud.box,
               // bx, by, bz, travel, air, against, enclosed (-1 open to air)
               cubes: cloud.cubes.map(c => [c[4], c[5], c[6], r(c[3]), c[7], c[8], r(c[9])]) };
    });
  }
  json('smoke.json', out);
}
world.World.clear();
world.clearWorldModels();

// --- Interiors (core/interior.js): from every cell over a block that's under a roof, a spread of them ---
{
  const interior = await load('js/core/interior.js');
  const out = {};
  for (const name of ['dev_level', 'test_b']) {
    world.World.clear();
    world.clearWorldModels();
    world.loadLevel(zone.unpackZone(readFileSync(join(golden, name + '.raw'))), new Map(), name);
    const found = [];
    for (const [key] of world.World) {
      const [x, y, z] = key.split(",").map(Number);
      if (world.getBlock(x, y + 1, z)) continue;
      const cell = { x, y: y + 1, z };
      const r = interior.buildInterior(cell);
      if (r) found.push([cell, r]);
    }
    found.sort((a, b) => a[0].x - b[0].x || a[0].z - b[0].z || a[0].y - b[0].y);
    const step = Math.max(1, Math.floor(found.length / 10));
    out[name] = { under: found.length, cases: found.filter((_, i) => i % step === 0).slice(0, 10).map(([cell, r]) => ({
      cell: [cell.x, cell.y, cell.z], roofY: r.roofY,
      roof: [...r.roof].sort((a, b) => a - b),
      walls: r.walls.map(w => [w.i, w.sides]).sort((a, b) => a[0] - b[0]),
      inside: r.inside.map(c => [c.x, c.z]).sort((a, b) => a[0] - b[0] || a[1] - b[1]) })) };
  }
  json('interior.json', out);
}
world.World.clear();
world.clearWorldModels();

// --- Trees (core/treegen.js): oaks by seed and age, two grown round something ---
{
  const tg = await load('js/core/treegen.js');
  const oak = tg.TREE_SPECIES.oak;
  const blockers = { roof: (x, y, z) => y >= 14, wall: (x, y, z) => x === 3 && y < 8 };
  const cases = [[4, 100, null], [838729, 500, null], [1, 20, null], [7, 160, null], [-3, 300, null], [42, 60, null],
                 [9, 200, 'roof'], [11, 160, 'wall']];
  const out = cases.map(([seed, age, blocked]) => {
    const t = tg.growTree(oak, seed, age, blocked ? blockers[blocked] : null);
    const keys = [...t.nodes.keys()];
    const index = new Map(keys.map((k, i) => [k, i]));
    const b = tg.treeBoxes(t);
    return { seed, age, blocked, leafRules: oak.leafRules, fork: t.fork, clearance: t.clearance ?? 0, flare: t.flare,
             nodes: [...t.nodes.values()].map(n => [...n.at, n.r, n.parent ? index.get(n.parent.join(',')) : -1]),
             leaves: [...t.leaves].map(([k, h]) => [...k.split(',').map(Number), h]),
             wood: b.wood, leafBoxes: b.leaves, all: b.all.length,
             shown: b.cells.map(c => [c[0], c[1], c[2], c[3], c[4]]) };
  });
  json('trees.json', out);
}

console.log(`wrote ${golden}`);
