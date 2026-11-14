// --- Golden data from WebBXB (plan §11: WebBXB is the reference until B4) ---
//
//   node tools/golden/make_golden.mjs <WebBXB checkout>
//
// Runs WebBXB's own code (js/core) and writes what BXBE's tests compare
// against into tests/golden/, and copies its levels into levels/. Rerun it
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
import { readFileSync, writeFileSync, mkdirSync, copyFileSync, readdirSync } from 'node:fs';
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
  copyFileSync(join(web, 'levels', f), join(levels, f));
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

console.log(`wrote ${golden}`);
