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

console.log(`wrote ${golden}`);
