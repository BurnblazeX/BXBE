#pragma once
#define FIELD_COMMON_IN  // for the shaders it's optional in (gicommon.slang)

// --- The field's march (render/field.h marchField, line for line) ---
//
// The field is occupancy in a shallow brick map: a tile's entry is its first
// brick, then kFieldWords u32s of the bricks stored, then as many of the
// bricks full; a stored brick is 16 u32s, voxel (x, y, z) bit x + b (y + b z).
// Then the Grid cells holding leaves (a bit each), which dim a march, and
// those holding glass, which tint it (render/field.h: the texel it came in
// by to the power of the blocks through it, the faces' loss; the tile's
// images word, its material's number + 1 in the glass pool, fieldBricks
// from the header's word 12); then
// its first brick in the distance band and the band's mask (render/field.h):
// 4 bits a voxel, the distance to the nearest solid voxel, for the cone.
// fieldTiles starts with a header of kFieldHeader u32s (render/field_pass.cpp
// writes it): the origin (metres, local voxel 0's low corner) and a voxel's
// side, the region in tiles, a voxel's length of leaves as extinction, the
// sun's cone on or off and its radius, where the band's bricks start in
// fieldBricks (after the solid ones), the penumbra's widest (voxels), where
// the glass's images start in fieldBricks (after the band's; a material's
// six faces of kTexelCount² linear RGB8 texels), whether any glass is in the field, where the
// albedo pool starts in fieldBricks (fieldAlbedo), the glass's tint's disc
// (tan of half glass_sun_size: fieldSunRay), the caustics' strength (word 16,
// glass_caustics: fieldPaneEntered). Coordinates are the field's local voxels;
// the including shader declares fieldTiles and fieldBricks
// (StructuredBuffer<uint>) before including this. After the tiles, each tile
// column's top (local tile y, -1 empty: int), x fastest; then each group's of
// kFieldGroup x kFieldGroup columns.
#include "scale.slang"

static const uint kFieldHeader = 20;
static const int kFieldGroup = 4;
static const int kFieldBand = 15;  // render/field.h

// u32s of a tile's entry (render/field.h FieldLayout::stride).
int fieldStride() {
  const int G = kGridCells;
  return 7 + 3 * kFieldWords + 2 * ((G * G * G + 31) / 32);
}

// The albedo GI's surface cache lights a face of local voxel v's tile with
// (render/field.h): its block's material's mean on that face (header word
// 14: where the surface pool starts in fieldBricks; a material's record,
// kFieldSurfaceWords, at its slot - 1), else its models' texture's mean, else
// a mid grey. face: +x -x +y -y +z -z.
float3 fieldAlbedo(int3 v, uint face) {
  const int3 tiles = int3(int(fieldTiles[4]), int(fieldTiles[5]), int(fieldTiles[6]));
  const int3 tile = clamp(v / kFieldVoxels, int3(0, 0, 0), tiles - 1);
  const int G = kGridCells;
  const uint e = kFieldHeader + uint(((tile.z * tiles.y + tile.y) * tiles.x + tile.x) * fieldStride()) +
                 uint(3 + 3 * kFieldWords + 2 * ((G * G * G + 31) / 32));
  const uint slot = fieldTiles[e];
  uint w = slot != 0u ? fieldBricks[fieldTiles[14] + (slot - 1u) + face] : fieldTiles[e + 1u];
  if (w == 0u) w = fieldTiles[e + 1u];
  if (w == 0u) return float3(0.35, 0.35, 0.35);
  return float3(float(w & 255u), float((w >> 8) & 255u), float((w >> 16) & 255u)) / 255.0;
}

static const uint kFieldSurfaceWords = 9;  // render/field.h kSurfaceWords

// What's at local voxel v (render/field.h's cells word): the slot of its Grid
// cell's part's material (its record's word + 1 in the surface pool), 0 for
// none there; models: whether the tile has model cubes (a cell with no part
// is then one of theirs).
uint fieldSurfaceAt(int3 v, out bool models) {
  models = false;
  const int3 tiles = int3(int(fieldTiles[4]), int(fieldTiles[5]), int(fieldTiles[6]));
  if (any(v < 0) || any(v >= tiles * kFieldVoxels)) return 0u;
  const int3 tile = v / kFieldVoxels;
  const int G = kGridCells, gs = kFieldVoxels / kGridCells;
  const uint e = kFieldHeader + uint(((tile.z * tiles.y + tile.y) * tiles.x + tile.x) * fieldStride()) +
                 uint(3 + 3 * kFieldWords + 2 * ((G * G * G + 31) / 32));
  models = fieldTiles[e + 1u] != 0u;
  const uint map = fieldTiles[e + 3u];
  if (map == 0u) return fieldTiles[e];
  // Per component: a vector of spec constants would be an invalid OpConstantComposite.
  const int3 g3 = max((v - tile * kFieldVoxels) / gs, int3(0, 0, 0));
  const int3 gc = int3(min(g3.x, G - 1), min(g3.y, G - 1), min(g3.z, G - 1));
  const uint c = uint(gc.x + G * (gc.y + G * gc.z));
  return (fieldBricks[fieldTiles[14] + map - 1u + (c >> 1)] >> ((c & 1u) * 16u)) & 0xFFFFu;
}

// A material's art layer on face f (+x -x +y -y +z -z), from its record (fieldSurfaceAt's slot).
uint fieldSurfaceLayer(uint slot, uint f) {
  return (fieldBricks[fieldTiles[14] + slot - 1u + 6u + (f >> 1)] >> ((f & 1u) * 16u)) & 0xFFFFu;
}

// The leaves' albedo in local voxel v's tile (its species' mean: world/model.cpp
// leafAlbedo, the entry's third albedo word), else a mid green.
float3 fieldLeafAlbedo(int3 v) {
  const int3 tiles = int3(int(fieldTiles[4]), int(fieldTiles[5]), int(fieldTiles[6]));
  const int3 tile = clamp(v / kFieldVoxels, int3(0, 0, 0), tiles - 1);
  const int G = kGridCells;
  const uint w = fieldTiles[kFieldHeader + uint(((tile.z * tiles.y + tile.y) * tiles.x + tile.x) * fieldStride()) +
                            uint(5 + 3 * kFieldWords + 2 * ((G * G * G + 31) / 32))];
  if (w == 0u) return float3(0.05, 0.12, 0.03);
  return float3(float(w & 255u), float((w >> 8) & 255u), float((w >> 16) & 255u)) / 255.0;
}

// Whether local voxel v is in a Grid cell of leaves.
bool fieldIsLeaf(int3 v) {
  const int3 tiles = int3(int(fieldTiles[4]), int(fieldTiles[5]), int(fieldTiles[6]));
  if (any(v < 0) || any(v >= tiles * kFieldVoxels)) return false;
  const int3 tile = v / kFieldVoxels;
  const int G = kGridCells, gs = kFieldVoxels / kGridCells;
  const int3 gc = (v - tile * kFieldVoxels) / gs;
  const int gi = gc.x + G * (gc.y + G * gc.z);
  const uint e = kFieldHeader + uint(((tile.z * tiles.y + tile.y) * tiles.x + tile.x) * fieldStride());
  return ((fieldTiles[e + 1u + uint(2 * kFieldWords + (gi >> 5))] >> uint(gi & 31)) & 1u) != 0u;
}

struct FieldHit {
  bool hit;
  float t;
  int3 voxel;
  int axis;  // the face's axis it came in through; -1: it started inside
  int steps;
  bool full;  // a full brick's voxel
  float pass;  // what the leaves crossed let through
  float3 tint; // what the glass crossed let through
  float vis;   // the cone's: min (d - 1/2) / (R t) over the band's voxels it crossed
  float visT;  // the t it was least at (the blocker, for the penumbra's width there); at a hit, t
  bool seeThrough;  // it crossed a tile with leaves or glass (a lamp's shadow then fires its disc's rays)
  bool glass;       // gGlassEntryStops: it stopped where it entered a pane (voxel, axis, t)
  bool leafed;      // it went into leaves: the first leaf voxel, the axis it came in by (-1 it started in them), the t
  int3 leafVoxel;
  int leafAxis;
  float leafT;
};

bool fieldBit(uint word, int i) { return ((word >> uint(i & 31)) & 1u) != 0; }

static const uint kGlassMapBit = 0x80000000u;  // render/field.h: a tile's glass images word is a cell map's
static const float kGlassDivScale = 63.0;      // render/field.h: a texel's top byte, its normal map's divergence
static const float kCausticLow = 0.25, kCausticHigh = 2.0;

// A face image's texel at (u, w) of the K x K face at base: its tint (linear
// RGB) times whether light gets through (w: 0 a solid texel, its top byte
// 0x80 alone, render/field.h kGlassSolidTexel); div, its normal map's divergence.
float4 fieldPaneTexel(uint base, int u, int w, out float div) {
  const int K = kTexelCount;
  const uint c = fieldBricks[base + uint(clamp(w, 0, K - 1) * K + clamp(u, 0, K - 1))];
  const bool solid = (c >> 24) == 0x80u;
  div = solid ? 0.0 : float(int(c) >> 24) / kGlassDivScale;
  return float4(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u), solid ? 0.0 : 255.0) / 255.0;
}

// The glass image's blur, voxels across per voxel along the march (0 none):
// a lamp's cone (fieldlamp.slang) sets its own, so a pane's tint is its image
// averaged over the cone's width where the cone crosses it, the flame's
// penumbra of the leading, not one ray's sharp copy of it (or a few rays'
// copies side by side: streaks).
static float gPaneBlur = 0.0;

// A pane a march entered at t across axis (-1: along the ray's longest) into
// voxel v, from its tile's image word (render/field.cpp paneEntered): the
// log of the entry texel's tint (the face it came in by, at the point it
// did; laid out as the terrain mesh lays a face's texels; with gPaneBlur, the
// image's mean over a square as wide as the cone there, bilinear taps, so it
// runs on smoothly as the cone slides across it) in xyz, what its two faces
// let through ((1 - F)^2, f0 0.04, at the angle it met them) in w, times the
// share of it that isn't solid (textures.h kSolidAlpha: a stained window's
// frame); solid: the texel it came in by is (the centre's, blurred or not).
// caustics (a sun or light's march): times 1 + glass_caustics x the metres
// from the ray's start x the texel's divergence (WebBXB's: a bump focuses).
float4 fieldPaneEntered(uint word, int3 v, float3 o, float3 d, float t, int axis, out bool solid, bool caustics = false) {
  solid = false;
  int a = axis;
  if (a < 0) a = abs(d.x) >= abs(d.y) && abs(d.x) >= abs(d.z) ? 0 : (abs(d.y) >= abs(d.z) ? 1 : 2);
  const float cosI = abs(d[a]);
  const float fr = 0.04 + 0.96 * pow(1.0 - cosI, 5.0);
  float4 pane = float4(0.0, 0.0, 0.0, (1.0 - fr) * (1.0 - fr));
  const int K = kTexelCount, F = kFieldVoxels;
  if ((word & kGlassMapBit) != 0u) {  // the glass cell's own material's
    const int G = kGridCells, gs = F / G;
    const int3 g3 = (v - (v / F) * F) / gs;
    const uint c = uint(g3.x + G * (g3.y + G * g3.z));
    word = (fieldBricks[fieldTiles[14] + (word & ~kGlassMapBit) - 1u + (c >> 1)] >> ((c & 1u) * 16u)) & 0xFFFFu;
  }
  if (word == 0u) return pane;
  const int face = 2 * a + (d[a] > 0.0 ? 1 : 0);  // going +a, it came in by the -a face
  // Along the face's tangents (scalars: a vector of the specialization constants won't build).
  const int ua = a == 0 ? 1 : 0, wa = a == 2 ? 1 : 2;
  const float qu = clamp(o[ua] + d[ua] * t, float(v[ua]), float(v[ua]) + 0.999);
  const float qw = clamp(o[wa] + d[wa] * t, float(v[wa]), float(v[wa]) + 0.999);
  const float fu = (qu - float((v[ua] / F) * F)) * float(K) / float(F);
  const float fw = (qw - float((v[wa] / F) * F)) * float(K) / float(F);
  const uint base = fieldTiles[12] + (word - 1u) * uint(6 * K * K) + uint(face * K * K);
  const float r = gPaneBlur * t * float(K) / float(F);  // the cone's half width there, texels
  float div, tapDiv;
  const float4 centre = fieldPaneTexel(base, int(floor(fu)), int(floor(fw)), div);
  solid = centre.w <= 0.0;
  float4 c;
  if (r < 0.5) {
    c = centre;
  } else {
    // N x N bilinear taps over the square, at most 1.5 texels apart (up to 8 x 8).
    const int N = clamp(int(ceil(2.0 * r / 1.5)), 2, 8);
    const float step = 2.0 * r / float(N);
    c = float4(0.0, 0.0, 0.0, 0.0);
    for (int j = 0; j < N; ++j) {
      for (int i = 0; i < N; ++i) {
        const float x = fu - r + (float(i) + 0.5) * step - 0.5, y = fw - r + (float(j) + 0.5) * step - 0.5;
        const int x0 = int(floor(x)), y0 = int(floor(y));
        const float ax = x - float(x0), ay = y - float(y0);
        c += lerp(lerp(fieldPaneTexel(base, x0, y0, tapDiv), fieldPaneTexel(base, x0 + 1, y0, tapDiv), ax),
                  lerp(fieldPaneTexel(base, x0, y0 + 1, tapDiv), fieldPaneTexel(base, x0 + 1, y0 + 1, tapDiv), ax), ay);
      }
    }
    c /= float(N * N);
  }
  // The glass's tint over what of it is glass; the solid share lets nothing through.
  pane.xyz = log(max(c.rgb / max(c.w, 1e-3), 1e-3));
  pane.w *= c.w;
  const float strength = asfloat(fieldTiles[16]);
  if (caustics && strength > 0.0 && !solid) pane.w *= clamp(1.0 + strength * t * asfloat(fieldTiles[3]) * div, kCausticLow, kCausticHigh);
  return pane;
}

// Whether local voxel v is in a Grid cell of glass (render/field.h Field::glassy),
// and its tile's glass images word (fieldPaneEntered's).
bool fieldGlassyAt(int3 v, out uint word) {
  word = 0u;
  const int3 tiles = int3(int(fieldTiles[4]), int(fieldTiles[5]), int(fieldTiles[6]));
  if (any(v < 0) || any(v >= tiles * kFieldVoxels)) return false;
  const int3 tile = v / kFieldVoxels;
  const int G = kGridCells, gs = kFieldVoxels / kGridCells, W = kFieldWords, LW = (G * G * G + 31) / 32;
  const uint e = kFieldHeader + uint(((tile.z * tiles.y + tile.y) * tiles.x + tile.x) * fieldStride());
  const int3 gc = (v - tile * kFieldVoxels) / gs;
  const int gi = gc.x + G * (gc.y + G * gc.z);
  if (!fieldBit(fieldTiles[e + uint(1 + 2 * W + LW + (gi >> 5))], gi)) return false;
  word = fieldTiles[e + uint(1 + 2 * W + 2 * LW)];
  return true;
}

// --- The walk through glass (WebBXB glass.js, boxgrid.js walkThroughGlass; render/field.h glassWalk, line for line) ---
// From o (local voxels, in a glass cell) along d (unit, refracted in), Grid
// cell to Grid cell while they're glass. At a cell that isn't: the texel of
// the face it would leave by solid (a frame) ends it there; else it refracts
// out (ior, glass to air), less that face's Fresnel (f0, Schlick on the air
// side's angle), or past the critical angle reflects back in and walks on,
// up to kGlassBounces times, then it's trapped. At most kGlassWalkCells cells.
static const int kGlassWalkCells = 32;  // WebBXB's GLASS_WALK_STEPS
static const int kGlassBounces = 4;     // WebBXB's GLASS_MAX_BOUNCES
static const uint kGlassOut = 0u, kGlassFrame = 1u, kGlassTrapped = 2u;
struct GlassWalk {
  uint end;     // kGlassOut, kGlassFrame, kGlassTrapped
  float3 p;     // where it ended (local voxels; on the face it left by)
  float3 d;     // its way out (refracted), else the way it was going
  int axis;     // the face's axis, and its outward normal
  float3 nOut;
  float len;    // voxels walked in the glass
  float pass;   // what the face it left by let through (1 - F)
  int3 cell;    // the last glass cell (Grid)
  int bounces;  // reflections inside (past the critical angle)
};
GlassWalk fieldGlassWalk(float3 o, float3 d, float ior, float f0) {
  const int gs = kFieldVoxels / kGridCells;
  GlassWalk w;
  w.end = kGlassTrapped;
  w.p = o;
  w.d = d;
  w.axis = 0;
  w.nOut = float3(0.0, 0.0, 0.0);
  w.len = 0.0;
  w.pass = 1.0;
  int3 cell = int3(floor(o / float(gs)));
  w.cell = cell;
  float3 p = o;
  int bounces = 0;
  w.bounces = 0;
  for (int i = 0; i < kGlassWalkCells; ++i) {
    float tBest = 3.4e38;
    int ax = 0;
    [unroll] for (int a = 0; a < 3; ++a) {
      if (d[a] != 0.0) {
        const float ta = (float((cell[a] + (d[a] > 0.0 ? 1 : 0)) * gs) - p[a]) / d[a];
        if (ta < tBest) {
          tBest = ta;
          ax = a;
        }
      }
    }
    tBest = max(tBest, 0.0);
    p += d * tBest;
    w.len += tBest;
    int3 next = cell;
    next[ax] += d[ax] > 0.0 ? 1 : -1;
    uint word;
    if (fieldGlassyAt(next * gs, word)) {
      cell = next;
      continue;
    }
    float3 nOut = float3(0.0, 0.0, 0.0);
    nOut[ax] = d[ax] > 0.0 ? 1.0 : -1.0;
    w.p = p;
    w.axis = ax;
    w.nOut = nOut;
    w.cell = cell;
    // The texel of the face it would leave by (as a ray coming in by it reads it).
    fieldGlassyAt(cell * gs, word);
    bool solid;
    const int3 v = clamp(int3(floor(p)), cell * gs, cell * gs + (gs - 1));
    fieldPaneEntered(word, v, p, -d, 0.0, ax, solid);
    if (solid) {
      w.end = kGlassFrame;
      w.d = d;
      return w;
    }
    const float3 t = refract(d, -nOut, ior);
    if (dot(t, t) < 1e-8) {  // past the critical angle: back in, mirrored in the face
      w.bounces = ++bounces;
      if (bounces > kGlassBounces) {
        w.d = d;
        return w;
      }
      d[ax] = -d[ax];
      continue;
    }
    const float F = f0 + (1.0 - f0) * pow(1.0 - abs(t[ax]), 5.0);
    w.end = kGlassOut;
    w.d = normalize(t);
    w.pass = 1.0 - F;
    return w;
  }
  w.p = p;
  w.d = d;
  w.cell = cell;
  return w;
}

// A tint kept in 8 bits a channel (the texel cache's sun tint word, the lights'
// lanes): sqrt(t / kTintMax), so a caustic's focus up to kCausticHigh fits,
// the dark end keeps its steps and white is 180 exactly.
static const float kTintMax = 65025.0 / 32400.0;  // (255 / 180)^2, just over kCausticHigh
uint3 fieldTint8(float3 t) { return uint3(round(sqrt(saturate(t / kTintMax)) * 255.0)); }
float3 fieldTintOf8(uint3 q) {
  const float3 a = float3(q) / 255.0;
  return a * a * kTintMax;
}

// What a march let through, as one number: the leaves' times the glass's mean.
float fieldPassOf(FieldHit h) { return h.pass * dot(h.tint, float3(1.0, 1.0, 1.0) / 3.0); }
// And in colour: the leaves' times the glass's tint.
float3 fieldThroughOf(FieldHit h) { return h.pass * h.tint; }

// Leaves the box lo..hi (voxels, inclusive): t, v and axis to the first voxel past it.
void fieldLeave(float3 o, float3 d, float3 inv, int3 lo, int3 hi, inout float t, inout int3 v, inout int axis) {
  float best = 3.4e38;
  int ax = 0;
  [unroll] for (int a = 0; a < 3; ++a) {
    if (d[a] == 0.0) continue;
    const float ta = (float(d[a] > 0.0 ? hi[a] + 1 : lo[a]) - o[a]) * inv[a];
    if (ta < best) {
      best = ta;
      ax = a;
    }
  }
  t = best;
  [unroll] for (int a = 0; a < 3; ++a) {
    if (a != ax) v[a] = clamp(int(floor(o[a] + d[a] * t)), lo[a], hi[a]);
  }
  v[ax] = d[ax] > 0.0 ? hi[ax] + 1 : lo[ax] - 1;
  axis = ax;
}

// Local voxel v's distance to the nearest solid voxel, 0 to kFieldBand
// (render/field_band.cpp Field::distance).
float fieldDistance(int3 v, int3 tiles) {
  const int G = kGridCells;
  const int LW = (G * G * G + 31) / 32;
  const int F = kFieldVoxels, b = kFieldBrick, n = kFieldBricks, W = kFieldWords, S = fieldStride();
  const int DM = 3 + 2 * W + 2 * LW;
  if (any(v < 0) || any(v >= tiles * F)) return float(kFieldBand);
  const int3 tile = v / F;
  const uint e = kFieldHeader + uint(((tile.z * tiles.y + tile.y) * tiles.x + tile.x) * S);
  const int3 inTile = v - tile * F;
  const int3 bc = inTile / b;
  const int bi = bc.x + n * (bc.y + n * bc.z);
  if (fieldBit(fieldTiles[e + 1 + uint(W + (bi >> 5))], bi)) return 0.0;
  const int3 inBrick = inTile - bc * b;
  const int vb = inBrick.x + b * (inBrick.y + b * inBrick.z);
  const uint maskWord = fieldTiles[e + uint(DM + (bi >> 5))];
  if (!fieldBit(maskWord, bi)) {
    const uint storedWord = fieldTiles[e + 1 + uint(bi >> 5)];
    if (!fieldBit(storedWord, bi)) return float(kFieldBand);
    uint index = fieldTiles[e];
    for (int w = 0; w < (bi >> 5); ++w) index += countbits(fieldTiles[e + 1 + uint(w)]);
    index += countbits(storedWord & ((1u << uint(bi & 31)) - 1u));
    return fieldBit(fieldBricks[index * 16u + uint(vb >> 5)], vb) ? 0.0 : float(kFieldBand);
  }
  uint index = fieldTiles[e + uint(DM - 1)];
  for (int w = 0; w < (bi >> 5); ++w) index += countbits(fieldTiles[e + uint(DM + w)]);
  index += countbits(maskWord & ((1u << uint(bi & 31)) - 1u));
  const uint word = fieldBricks[fieldTiles[10] + index * 64u + uint(vb >> 3)];
  return float((word >> uint((vb & 7) * 4)) & 15u);
}

// The band's distance at q (local voxels, continuous), trilinear between the
// voxel centres round it (render/field.cpp distanceAt: WebBXB read its field
// filtered, so the cone's penumbra is smooth, not copies of the silhouette a
// voxel apart).
float fieldDistanceAt(float3 q, int3 tiles) {
  const float3 g = q - 0.5;
  const int3 i = int3(floor(g));
  const float3 w = g - float3(i);
  const float c00 = lerp(fieldDistance(i, tiles), fieldDistance(i + int3(1, 0, 0), tiles), w.x);
  const float c01 = lerp(fieldDistance(i + int3(0, 1, 0), tiles), fieldDistance(i + int3(1, 1, 0), tiles), w.x);
  const float c10 = lerp(fieldDistance(i + int3(0, 0, 1), tiles), fieldDistance(i + int3(1, 0, 1), tiles), w.x);
  const float c11 = lerp(fieldDistance(i + int3(0, 1, 1), tiles), fieldDistance(i + int3(1, 1, 1), tiles), w.x);
  return lerp(lerp(c00, c01, w.y), lerp(c10, c11, w.y), w.z);
}
static const float kFieldDistSlack = 2.75;  // render/field.cpp kDistSlack

// From o along d (local voxels), at most maxT along it and maxSteps steps.
// tiles: the region's size in tiles.
// Glass seen through glass (texelgi.slang glassMain's second pane): a march
// stops where it enters a pane (h.glass), untinted by it, to refract in there.
static bool gGlassEntryStops = false;
#ifdef TIER_A
// --- Tier A: the march's hard rays as ray queries (render/rt_scene.h, line for line with marchFieldRt) ---
//
// The TLAS holds the field's solid faces that meet air (geometries 0-5: 2
// axis + 1 where the face looks along -axis) and the faces where one kind of
// Grid cell meets another (none, leaves, glass: 6 + axis, not opaque), in
// local voxels; the header's word 17 says it holds this field. The
// see-through faces before the hit are kept (the nearest kRtSeeMost; more:
// false, and the march runs as Tier B's) and taken in order as the march
// takes leaves and glass (fieldRtSeeThrough). The hit as the march's: the
// voxel behind the face (in its plane the one the point is in, nudged into
// the rectangle by where it is in it), its axis, its t.
[[vk::binding(39, 0)]] RaytracingAccelerationStructure fieldScene;

// The see-through faces a query keeps (render/rt_scene.h kRtSeeThroughMost):
// the nearest; past them the ray is queried again from the last.
static const int kRtSeeMost = 8;

// A local voxel's Grid cell's kind: 0 none (off the field too), 1 leaves, 2 glass (word: its images').
int fieldKindAt(int3 v, out uint word) {
  if (fieldGlassyAt(v, word)) return 2;
  return fieldIsLeaf(v) ? 1 : 0;
}

// What the march makes of the leaves and glass along a ray, a face where the
// kind of Grid cell changes at a time (field.h marchSeeThrough, line for line).
struct RtWalk {
  int kind;     // the kind it's in
  float from;   // since t
  float3 pane;  // the pane it's in: its texel's log
};

// The stretch up to t in the kind it's in: false, the leaves let nothing through.
bool rtWalkTo(inout RtWalk w, float t, inout FieldHit h) {
  if (w.kind == 2) h.tint *= exp(w.pane * ((t - w.from) / float(kFieldVoxels)));
  if (w.kind == 1) {
    h.pass *= exp(-asfloat(fieldTiles[7]) * (t - w.from));
    if (h.pass < 1e-3) return false;
  }
  w.from = t;
  return true;
}

// A face at t (axis: the one it's across, -1 the start): false, the march stops (h holds it).
bool rtWalkFace(inout RtWalk w, float3 o, float3 d, float t, int axis, bool glassStops, bool caustics, inout FieldHit h) {
  if (!rtWalkTo(w, t, h)) return false;
  const int3 v = int3(floor(o + d * (t + 1.0e-4)));
  uint word;
  const int next = fieldKindAt(v, word);
  if (next == 1 && !h.leafed) {
    h.leafed = true;
    h.leafVoxel = v;
    h.leafAxis = axis;
    h.leafT = t;
  }
  if (next == 2 && w.kind != 2) {  // a pane entered: the texel it came in by
    bool solid;
    const float4 p = fieldPaneEntered(word, v, o, d, t, axis, solid, caustics);
    if ((solid && glassStops) || (gGlassEntryStops && axis >= 0)) {
      h.hit = true;
      h.t = t;
      h.voxel = v;
      h.axis = axis;
      h.vis = 0.0;
      h.visT = t;
      h.glass = !solid;
      return false;
    }
    w.pane = p.xyz;
    h.tint *= p.w;
    if (p.w <= 0.0) return false;  // nothing gets through
  }
  w.kind = next;
  return true;
}

// The march as ray queries: the nearest opaque face, the see-through faces
// before it taken in order (kRtSeeMost a query; more, queried again from the
// last taken), the hit as the march's.
void fieldRtQuery(float3 o, float3 d, float maxT, bool glassStops, bool inGlass0, bool caustics, inout FieldHit h) {
  h.steps = 1;
  RtWalk w;
  w.kind = inGlass0 ? 2 : 0;  // in a pane at the start: untinted by it
  w.from = 0.0;
  w.pane = float3(0.0, 0.0, 0.0);
  if (!inGlass0 && all(o >= 0.0) && all(o < float3(fieldTileCount() * kFieldVoxels))) {
    uint word;
    if (fieldKindAt(int3(floor(o)), word) != 0) {
      h.seeThrough = true;
      if (!rtWalkFace(w, o, d, 0.0, -1, glassStops, caustics, h)) return;
    }
  }
  float tMin = 0.0;
  for (int pass = 0; pass < 64; ++pass) {
    RayDesc ray;
    ray.Origin = o;
    ray.Direction = d;
    ray.TMin = tMin;
    ray.TMax = maxT;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(fieldScene, RAY_FLAG_NONE, 0xFF, ray);
    float ft[kRtSeeMost];
    int fa[kRtSeeMost];
    int n = 0;
    float dropped = 1.0e30;  // the nearest face left out
    while (q.Proceed()) {
      if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
      const float t = q.CandidateTriangleRayT();
      const int a = int(q.CandidateGeometryIndex()) - 6;
      if (pass > 0 && t <= tMin) continue;  // taken in the last query
      if (n < kRtSeeMost) {
        ft[n] = t;
        fa[n] = a;
        ++n;
        continue;
      }
      int far = 0;  // full: it takes the farthest's place if nearer
      for (int i = 1; i < n; ++i) far = ft[i] > ft[far] ? i : far;
      if (t < ft[far]) {
        dropped = min(dropped, ft[far]);
        ft[far] = t;
        fa[far] = a;
      } else {
        dropped = min(dropped, t);
      }
    }
    const bool hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    const float end = hit ? q.CommittedRayT() : maxT;
    const bool more = dropped <= end;  // faces left out before the end: query again
    // Those to take now, in order: before the end, and if more come, before the nearest left out.
    for (int i = 1; i < n; ++i) {
      const float t = ft[i];
      const int a = fa[i];
      int j = i - 1;
      while (j >= 0 && ft[j] > t) {
        ft[j + 1] = ft[j];
        fa[j + 1] = fa[j];
        --j;
      }
      ft[j + 1] = t;
      fa[j + 1] = a;
    }
    int took = 0;
    for (int i = 0; i < n; ++i) {
      // Past the end; or, more to come, at the nearest left out (it and those at its t come again)
      // unless that's all there is (more than kRtSeeMost at one t: the rest lost).
      if (ft[i] > end || (more && ft[i] >= dropped && took > 0)) break;
      h.seeThrough = true;
      if (!rtWalkFace(w, o, d, ft[i], fa[i], glassStops, caustics, h)) return;
      tMin = ft[i];
      ++took;
    }
    if (more) continue;
    if (!rtWalkTo(w, end, h) || !hit) return;
    const uint g = q.CommittedGeometryIndex();
    const float t = q.CommittedRayT();
    const int a = int(g >> 1);
    const float sgn = (g & 1u) != 0u ? -1.0 : 1.0;  // the face's normal along its axis
    h.hit = true;
    if (d[a] * sgn > 0.0) {  // met from behind: it started in a solid voxel
      h.t = 0.0;
      h.axis = -1;
      h.voxel = int3(floor(o));
      h.visT = 0.0;
      return;
    }
    h.t = t;
    h.axis = a;
    h.visT = t;
    // Where in the rectangle: its triangles are corners 0 1 2 and 0 2 3 of (u0 v0) (u1 v0) (u1 v1) (u0 v1).
    const float2 b = q.CommittedTriangleBarycentrics();
    const float2 st = (q.CommittedPrimitiveIndex() & 1u) == 0u ? float2(b.x + b.y, b.y) : float2(b.x, b.x + b.y);
    const float3 p = o + d * t;
    const int ua = (a + 1) % 3, va = (a + 2) % 3;
    const float k = round(p[a]);
    h.voxel[a] = sgn > 0.0 ? int(k) - 1 : int(k);
    h.voxel[ua] = int(floor(p[ua] + (0.5 - st.x) * 2.0e-3));
    h.voxel[va] = int(floor(p[va] + (0.5 - st.y) * 2.0e-3));
    return;
  }
}

// Whether anything solid is along o + t d, 0 <= t <= maxT, and where (the
// first found, not the nearest): a shadow ray, leaves and glass passed over.
bool fieldRtBlocked(float3 o, float3 d, float maxT, out float t) {
  RayDesc ray;
  ray.Origin = o;
  ray.Direction = d;
  ray.TMin = 0.0;
  ray.TMax = maxT;
  RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
  q.TraceRayInline(fieldScene, RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF, ray);
  q.Proceed();
  t = q.CommittedRayT();
  return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

// A cone (coneR its radius a voxel along) on the RT cores, which trace rays,
// not cones: the centre ray (fieldRtQuery: false, the march as Tier B's),
// then kRtConeRays across the cone's disc (a Vogel spiral, the same at every
// point: turned by a hash of o, neighbours' counts differed by a ray or two at
// random and a penumbra drew as stipple; the same rays everywhere move as the
// point does, so it grades in steps of a ray), solids only, as the cone sees only solids. vis as the cone's: 0 where
// the centre is just clear (an edge halves the disc), 1 once the whole disc
// is: 2 f - 1 of the disc's open share f, so the penumbra lies outside the
// hard shadow, as the march's min (d - 1/2) / (R t) puts it (the disc's own
// share, both sides of the edge, drew it half as wide and hard-edged).
// visT: the blocked rays' mean t, the blocker the penumbra's width is taken
// at (fieldSunCone's blend).
static const uint kRtConeRays = 12u;

void fieldRtCone(float3 o, float3 d, float maxT, float coneR, bool glassStops, bool inGlass0, bool caustics, inout FieldHit h) {
  fieldRtQuery(o, d, maxT, glassStops, inGlass0, caustics, h);
  if (h.hit) return;
  const float3 u = normalize(cross(d, abs(d.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
  const float3 w = cross(d, u);
  const float turn = 0.0;
  uint blocked = 0u;
  float tSum = 0.0;
  for (uint i = 0u; i < kRtConeRays; ++i) {
    const float rho = sqrt((float(i) + 0.5) / float(kRtConeRays)) * coneR;
    const float phi = float(i) * 2.39996323 + turn;
    const float3 di = normalize(d + (u * cos(phi) + w * sin(phi)) * rho);
    float t;
    if (fieldRtBlocked(o, di, maxT, t)) {
      ++blocked;
      tSum += t;
    }
  }
  h.vis = saturate(2.0 * float(kRtConeRays - blocked) / float(kRtConeRays) - 1.0);
  h.visT = blocked > 0u ? tSum / float(blocked) : 1.0e30;
  return;
}
#endif

FieldHit fieldMarch(float3 o, float3 d, float maxT, int maxSteps, int3 tiles, float coneR, bool glassStops = false,
                    bool inGlass0 = false, bool caustics = false) {
  FieldHit h;
  h.hit = false;
  h.t = 0;
  h.voxel = int3(0);
  h.axis = -1;
  h.steps = 0;
  h.full = false;
  h.pass = 1.0;
  h.tint = float3(1.0, 1.0, 1.0);
  h.vis = 1.0;
  h.visT = 1.0e30;
  h.seeThrough = false;
  h.glass = false;
  h.leafed = false;
  h.leafVoxel = int3(0);
  h.leafAxis = -1;
  h.leafT = 0.0;
#ifdef TIER_A
  // On the RT cores: a hard ray, or a cone as rays across it. No march in
  // these shaders (the driver inlines every call, and the march beside the
  // queries ran its compiler out of memory); `rt 0` loads the plain ones.
  // Until the TLAS holds this field (header word 17), nothing is hit.
  if (fieldTiles[17] != 0u) {
    if (coneR <= 0.0) fieldRtQuery(o, d, maxT, glassStops, inGlass0, caustics, h);
    else fieldRtCone(o, d, maxT, coneR, glassStops, inGlass0, caustics, h);
  }
  return h;
#else
  const int G = kGridCells;
  const int LW = (G * G * G + 31) / 32;
  const int F = kFieldVoxels, b = kFieldBrick, n = kFieldBricks, W = kFieldWords, S = fieldStride();
  const int GA = 1 + 2 * W + LW, IA = 1 + 2 * W + 2 * LW;  // the glass mask and image in an entry
  const int DM = 3 + 2 * W + 2 * LW;  // the band's mask in an entry; its first brick just before
  bool inGlass = inGlass0;  // the last voxel was glass: the next glass voxel isn't a pane entered (inGlass0: it starts in a pane, untinted)
  float3 pane = float3(0.0, 0.0, 0.0);  // the pane it's in: its texel's log
  const bool cone = coneR > 0.0;
  const float capR = asfloat(fieldTiles[11]);  // the penumbra's widest, voxels (render/field.h kSunPenumbraCap)
  const uint distAt = fieldTiles[10];
  const int gs = F / G;
  const float k = asfloat(fieldTiles[7]);  // a voxel's length of leaves
  const int3 D = tiles * F;
  const float3 inv = float3(d.x != 0.0 ? 1.0 / d.x : 0.0, d.y != 0.0 ? 1.0 / d.y : 0.0, d.z != 0.0 ? 1.0 / d.z : 0.0);
  // Clipped to the region.
  float t0 = 0, t1 = maxT;
  int axis = -1;
  [unroll] for (int a = 0; a < 3; ++a) {
    if (d[a] == 0.0) {
      if (o[a] < 0.0 || o[a] >= float(D[a])) return h;
      continue;
    }
    float ta = (0.0 - o[a]) * inv[a], tb = (float(D[a]) - o[a]) * inv[a];
    if (ta > tb) {
      const float s = ta;
      ta = tb;
      tb = s;
    }
    if (ta > t0) {
      t0 = ta;
      axis = a;
    }
    t1 = min(t1, tb);
  }
  if (t0 > t1) return h;
  int3 v = clamp(int3(floor(o + d * t0)), int3(0), D - 1);
  if (axis >= 0) v[axis] = d[axis] > 0.0 ? 0 : D[axis] - 1;
  float t = t0;
  for (; h.steps < maxSteps; ++h.steps) {
    if (t > maxT || any(v < 0) || any(v >= D)) return h;
    const int3 tile = v / F;
    const uint e = kFieldHeader + uint(((tile.z * tiles.y + tile.y) * tiles.x + tile.x) * S);
    uint anyBits = 0, leafBits = 0, glassBits = 0;
    const bool reading = cone;
    if (reading) {
      for (int w = 0; w < W; ++w) anyBits |= fieldTiles[e + uint(DM + w)];
    }
    for (int w = 0; w < 2 * W; ++w) anyBits |= fieldTiles[e + 1 + uint(w)];
    for (int w = 0; w < LW; ++w) leafBits |= fieldTiles[e + 1 + uint(2 * W + w)];
    for (int w = 0; w < LW; ++w) glassBits |= fieldTiles[e + uint(GA + w)];
    if ((anyBits | leafBits | glassBits) == 0) {
      inGlass = false;
      // Above its group's top: the group, up to the region's, in one step;
      // above its column's, the column.
      const uint tops = kFieldHeader + uint(tiles.x * tiles.y * tiles.z * S);
      const int2 g = tile.xz / kFieldGroup;
      const int groupsX = (tiles.x + kFieldGroup - 1) / kFieldGroup;
      const int groupTop = int(fieldTiles[tops + uint(tiles.x * tiles.z + g.y * groupsX + g.x)]);
      int3 lo = tile * F, hi = lo + F - 1;
      if (tile.y > groupTop) {
        lo = int3(g.x * kFieldGroup * F, (groupTop + 1) * F, g.y * kFieldGroup * F);
        hi = int3(min(lo.x + kFieldGroup * F, D.x) - 1, D.y - 1, min(lo.z + kFieldGroup * F, D.z) - 1);
      } else {
        const int top = int(fieldTiles[tops + uint(tile.z * tiles.x + tile.x)]);
        if (tile.y > top) {
          lo.y = (top + 1) * F;
          hi.y = D.y - 1;
        }
      }
      fieldLeave(o, d, inv, lo, hi, t, v, axis);
      continue;
    }
    const int3 inTile = v - tile * F;
    const int3 bc = inTile / b;
    const int bi = bc.x + n * (bc.y + n * bc.z);
    const int3 gc = inTile / gs;
    const int gi = gc.x + G * (gc.y + G * gc.z);
    const bool leafy = leafBits != 0 && fieldBit(fieldTiles[e + 1 + uint(2 * W + (gi >> 5))], gi);
    const bool glassy = glassBits != 0 && fieldBit(fieldTiles[e + uint(GA + (gi >> 5))], gi);
    if ((leafBits | glassBits) != 0u) h.seeThrough = true;
    if (leafy && !h.leafed) {
      h.leafed = true;
      h.leafVoxel = v;
      h.leafAxis = axis;
      h.leafT = t;
    }
    if (glassy && !inGlass) {  // a pane entered: the texel it came in by
      bool solid;
      const float4 p = fieldPaneEntered(fieldTiles[e + uint(IA)], v, o, d, t, axis, solid, caustics);
      if ((solid && glassStops) || (gGlassEntryStops && axis >= 0)) {
        h.hit = true;
        h.t = t;
        h.voxel = v;
        h.axis = axis;
        h.vis = 0.0;
        h.visT = t;
        h.glass = !solid;
        return h;
      }
      pane = p.xyz;
      h.tint *= p.w;
      if (p.w <= 0.0) return h;  // nothing gets through
    }
    inGlass = glassy;
    const float tIn = t;
    float jump = 0.0;  // the band's room ahead: sphere traced past it
    const bool full = fieldBit(fieldTiles[e + 1 + uint(W + (bi >> 5))], bi);
    bool hit = full;
    const bool band = reading && fieldBit(fieldTiles[e + uint(DM + (bi >> 5))], bi);
    if (!full) {
      const uint storedWord = fieldTiles[e + 1 + uint(bi >> 5)];
      if (!fieldBit(storedWord, bi) && !band) {
        // The brick, and in a tile with leaves or glass the Grid cell too: alike all through.
        int3 lo = tile * F + bc * b, hi = lo + b - 1;
        if ((leafBits | glassBits) != 0) {
          lo = max(lo, tile * F + gc * gs);
          hi = min(hi, tile * F + gc * gs + gs - 1);
        }
        fieldLeave(o, d, inv, lo, hi, t, v, axis);
        if (glassy) h.tint *= exp(pane * ((t - tIn) / float(F)));
        if (leafy) {
          h.pass *= exp(-k * (t - tIn));
          if (h.pass < 1e-3) return h;
        }
        continue;
      }
      const int3 inBrick = inTile - bc * b;
      const int vb = inBrick.x + b * (inBrick.y + b * inBrick.z);
      if (fieldBit(storedWord, bi)) {
        uint index = fieldTiles[e];
        for (int w = 0; w < (bi >> 5); ++w) index += countbits(fieldTiles[e + 1 + uint(w)]);
        index += countbits(storedWord & ((1u << uint(bi & 31)) - 1u));
        hit = fieldBit(fieldBricks[index * 16u + uint(vb >> 5)], vb);
      }
      if (band && !hit && t >= 1.0) {
        // The cone: how much room there is beside the ray here, over its width.
        const uint maskWord = fieldTiles[e + uint(DM + (bi >> 5))];
        uint index = fieldTiles[e + uint(DM - 1)];
        for (int w = 0; w < (bi >> 5); ++w) index += countbits(fieldTiles[e + uint(DM + w)]);
        index += countbits(maskWord & ((1u << uint(bi & 31)) - 1u));
        const uint word = fieldBricks[distAt + index * 64u + uint(vb >> 3)];
        const float dist = float((word >> uint((vb & 7) * 4)) & 15u);
        // Where the voxels round it could make it less, the room read
        // trilinear at the ray's middle through the voxel.
        float room = dist, at = t;
        if ((dist - kFieldDistSlack - 0.5) / min(coneR * t, capR) < h.vis) {
          float out = maxT;
          [unroll] for (int a = 0; a < 3; ++a) {
            if (d[a] != 0.0) out = min(out, (float(v[a] + (d[a] > 0.0 ? 1 : 0)) - o[a]) * inv[a]);
          }
          at = 0.5 * (t + max(out, t));
          room = fieldDistanceAt(o + d * at, tiles);
        }
        const float cv = max(room - 0.5, 0.0) / min(coneR * at, capR);
        if (cv < h.vis) {
          h.vis = cv;
          h.visT = at;
        }
        // Nothing solid within dist - 2.5 of anywhere in this voxel (the
        // distance is centre to centre, rounded): jump that far, as WebBXB's
        // sphere trace did. Not through leaves or glass (the distances don't
        // see them), nor into a tile that has any.
        if (dist >= 4.0 && (leafBits | glassBits) == 0u) {
          jump = dist - 2.5;
          const int3 to = int3(floor(o + d * (t + jump))) / F;
          if (any(to != tile) && all(to >= 0) && all(to < tiles)) {
            const uint there = kFieldHeader + uint(((to.z * tiles.y + to.y) * tiles.x + to.x) * S);
            for (int w = 0; w < 2 * LW; ++w) {
              if (fieldTiles[there + 1 + uint(2 * W + w)] != 0u) jump = 0.0;
            }
          }
        }
        if (h.vis <= 0.0) {
          h.hit = true;
          h.t = t;
          h.voxel = v;
          h.axis = axis;
          return h;
        }
      }
    }
    if (hit) {
      h.hit = true;
      h.t = t;
      h.voxel = v;
      h.axis = axis;
      h.full = full;
      h.vis = 0.0;
      h.visT = t;
      return h;
    }
    if (jump > 0.0) {
      t += jump;
      v = int3(floor(o + d * t));
      axis = -1;
    } else {
      fieldLeave(o, d, inv, v, v, t, v, axis);
    }
    if (glassy) h.tint *= exp(pane * ((t - tIn) / float(F)));
    if (leafy) {
      h.pass *= exp(-k * (t - tIn));
      if (h.pass < 1e-3) return h;
    }
  }
  return h;
#endif
}

// --- The sun through the field, at a texel ---
//
// p: the texel's centre on its face (texelCentre), n the face's normal, L
// toward the sun. The header's mode (word 8, FieldPass::setSun): 0 one hard
// ray; 1 WebBXB's cone, one ray widened over the sun's disc (the room beside
// it in the distance band over the cone's width, so the penumbra grows with
// the distance to what casts it); 2 hard rays jittered over the disc and the
// texel, kSunRays of them averaged, the same pattern at every texel: the
// texel cache (texelsun.slang) fires them a world tick and keeps them for the
// frames between, anything else fires them every frame.
// Word 9: tan of half the sun's angle. What gets through: 0 behind anything
// solid, the leaves' share through them, times the cone's; and the glass's
// tint (a colour), apart: the texel cache blends the first, not the tint.

static const uint kSunRays = 9;  // a 3 x 3 grid (fieldSunJitter)

float3 fieldLocal(float3 p) {
  const float voxel = asfloat(fieldTiles[3]);
  return (p - float3(asfloat(fieldTiles[0]), asfloat(fieldTiles[1]), asfloat(fieldTiles[2]))) / voxel;
}

float3 fieldWorld(float3 v) {
  return float3(asfloat(fieldTiles[0]), asfloat(fieldTiles[1]), asfloat(fieldTiles[2])) + v * asfloat(fieldTiles[3]);
}

int3 fieldTileCount() { return int3(int(fieldTiles[4]), int(fieldTiles[5]), int(fieldTiles[6])); }

// Whether field voxel v (local) is above its tile column's top, or out of the field.
bool fieldAboveTops(float3 v) {
  const int3 tiles = fieldTileCount();
  const int F = kFieldVoxels;
  const int3 vi = int3(floor(v));
  if (any(vi < 0) || any(vi >= tiles * F)) return true;
  const uint tops = kFieldHeader + uint(tiles.x * tiles.y * tiles.z * fieldStride());
  const int3 tile = vi / F;
  return tile.y > int(fieldTiles[tops + uint(tile.z * tiles.x + tile.x)]);
}

// From half a voxel off the face (a slope's plane, a voxel: its steps are inscribed under it).
float3 fieldSunOrigin(float3 p, float3 n) {
  const float3 an = abs(n);
  const bool axial = max(an.x, max(an.y, an.z)) > 0.99;
  return fieldLocal(p) + n * (axial ? 0.5 : 1.0);
}

// --- The sun map: the far half of the sun's shadow (render/sun_map.cpp; WebBXB core/sunmap.js) ---
//
// A depth map from the sun: each texel how far along the sun (s, metres over
// a base) the first surface it meets is, 0 nothing; its texels two field
// voxels. A receiver on it marches to the reach (fieldSunReach: where the
// ray leaves the field) and fades its march out over the last 3%; the map
// counts the blockers past where that fade starts, fading them in.
// Softened as the cone is: a search for the blockers' mean distance, then a
// grid of bilinear taps over the penumbra (R times that, capped as the
// cone's), at most side x side, the receiver's own box filter read 1 - 2f
// (the penumbra outside the edge, as the cone's). Bindings 21 (the depth,
// a nearest sampler for gathers) and 22 (its numbers below), declared here:
// only the shaders that call fieldSun read them.
[[vk::binding(21, 0)]] Sampler2D<float> sunMapDepth;
[[vk::binding(22, 0)]] StructuredBuffer<uint> sunMapParams;  // sun_map.cpp kSunMapWords

// The words: 0-15 the view's rows; 16-18 the sun it was drawn for; 19 the
// base; 20 its size, texels; 21 a texel, metres; 22 half its side, metres;
// 23 on; 24 the softening grid's widest side (0 one hard tap); 25 where the
// march's fade starts, a share of the reach; 26 the penumbra's widest, metres.
float sunMapF(uint i) { return asfloat(sunMapParams[i]); }
static const float kSunMapTapSpacing = 1.5;   // the widest apart its taps are, texels
static const int kSunMapMaxSide = 8;
static const int kSunMapSearch = 4;

// How far a march from p goes toward the sun, and where the map takes over.
struct SunReach {
  float maxT, from, span;  // voxels: the march's end, its fade's start and length
  float fromM, spanM;      // the same in metres, for the map
  bool map;
  float2 px;               // where p is on the map, texels
};

// The far part's occlusion of four depths (one gather) at receiver depth sp.
float4 sunMapOcc(float4 d, float sp, SunReach r) { return saturate((d - sp - r.fromM) / r.spanM); }

// A bilinear tap at q (texels): its four texels' occlusions, blended.
float sunMapTap(float2 q, float sp, SunReach r) {
  const float size = sunMapF(20);
  const float2 g = q - 0.5;
  const float2 f = frac(g);
  const float4 o = sunMapOcc(sunMapDepth.Gather((floor(g) + 1.0) / size), sp, r);
  // Gather's order: w (0, 0), z (1, 0), x (0, 1), y (1, 1).
  return lerp(lerp(o.w, o.z, f.x), lerp(o.x, o.y, f.x), f.y);
}

// The far half's visibility at p (1 lit).
float sunMapFar(float3 p, SunReach r, bool hard) {
  const float sp = dot(p, float3(sunMapF(16), sunMapF(17), sunMapF(18))) - sunMapF(19);
  const int side = hard ? 0 : int(sunMapParams[24]);
  if (side <= 0) return 1.0 - sunMapTap(r.px, sp, r);
  const float size = sunMapF(20), texel = sunMapF(21), cap = sunMapF(26), coneR = asfloat(fieldTiles[9]);
  // Where the blockers are: their mean distance over the widest penumbra.
  const float search = cap / texel;
  float sum = 0.0, count = 0.0;
  for (int i = 0; i < kSunMapSearch; ++i) {
    for (int j = 0; j < kSunMapSearch; ++j) {
      const float2 at = (float2(float(i), float(j)) + 0.5) / float(kSunMapSearch) * 2.0 - 1.0;
      const float b = sunMapDepth.SampleLevel((r.px + at * search) / size, 0.0) - sp;
      if (b > r.fromM) {
        sum += b;
        count += 1.0;
      }
    }
  }
  if (count == 0.0) return 1.0 - sunMapTap(r.px, sp, r);  // a lone edge between the search's taps
  // Blockers all round, as far as the widest penumbra: inside the shadow.
  if (count == float(kSunMapSearch * kSunMapSearch)) return 1.0 - sunMapTap(r.px, sp, r);
  // The grid this penumbra needs: enough taps that none is more than
  // kSunMapTapSpacing from the next, up to side; past that they spread.
  const float want = max(min(coneR * sum / count, cap) / texel, 0.5);
  const float g = clamp(ceil(want * 2.0 / kSunMapTapSpacing), 1.0, float(side));
  float occ = 0.0;
  for (int i = 0; i < kSunMapMaxSide; ++i) {
    for (int j = 0; j < kSunMapMaxSide; ++j) {
      if (float(i) >= g || float(j) >= g) continue;
      const float2 cell = (float2(float(i), float(j)) + 0.5) / g * 2.0 - 1.0;
      occ += sunMapTap(r.px + cell * want, sp, r);
    }
  }
  return saturate(1.0 - occ / (g * g) * 2.0);
}

// The reach (WebBXB's sunSoftReach): as far as the ray stays in the field,
// whose march is the finer, so the map counts only what the field doesn't
// hold and nearly every shadow in view is the march's; the march skips the
// air above the tops, so a long reach costs little. A receiver outside the field marches kSunMapMinReach for its
// contact shadows, never less, so none reads its own surface in the map.
static const float kSunMapMinReach = 1.5;
SunReach fieldSunReach(float3 p) {
  SunReach r;
  r.maxT = 1.0e6;
  r.from = r.fromM = 1.0e30;
  r.span = r.spanM = 1.0;
  r.map = false;
  r.px = float2(0.0, 0.0);
  if (sunMapParams[23] == 0u) return r;
  const float4 P = float4(p, 1.0);
  const float2 ndc = float2(dot(float4(sunMapF(0), sunMapF(1), sunMapF(2), sunMapF(3)), P),
                            dot(float4(sunMapF(4), sunMapF(5), sunMapF(6), sunMapF(7)), P));
  if (abs(ndc.x) >= 1.0 || abs(ndc.y) >= 1.0) return r;
  r.map = true;
  r.px = (ndc * 0.5 + 0.5) * sunMapF(20);
  // Where the ray toward the sun leaves the field (0 when p is outside it).
  const float voxel = asfloat(fieldTiles[3]);
  const float3 L = float3(sunMapF(16), sunMapF(17), sunMapF(18));
  const float3 o = fieldLocal(p), hiB = float3(fieldTileCount() * kFieldVoxels);
  float exitT = 1.0e9;
  [unroll] for (int a = 0; a < 3; ++a) {
    if (abs(L[a]) > 1e-5) exitT = min(exitT, ((L[a] > 0.0 ? hiB[a] : 0.0) - o[a]) / L[a]);
  }
  const bool inside = all(o >= 0.0) && all(o < hiB);
  const float reach = max(inside ? exitT * voxel : 0.0, kSunMapMinReach);
  r.fromM = reach * sunMapF(25);
  r.spanM = max(reach - r.fromM, 1e-3);
  r.maxT = reach / voxel;
  r.from = r.fromM / voxel;
  r.span = r.spanM / voxel;
  return r;
}

// The far part at p: the map's, or 1 off it (the march went all the way).
// hard: one tap (sun_shadow hard).
float fieldSunFar(SunReach r, float3 p, bool hard = false) { return r.map ? sunMapFar(p, r, hard) : 1.0; }

// The march's part from o along L (cone radius coneR, 0 a ray), to the reach.
float fieldSunNearHit(FieldHit h, SunReach r) {
  if (h.hit) return saturate((h.t - r.from) / r.span);
  return h.pass * lerp(saturate(h.vis), 1.0, saturate((h.visT - r.from) / r.span));
}
float fieldSunNear(float3 o, float3 L, float coneR, SunReach r) {
  const int3 tiles = fieldTileCount();
  const int steps = (tiles.x + tiles.y + tiles.z) * kFieldVoxels;
  return fieldSunNearHit(fieldMarch(o, L, r.maxT, steps, tiles, coneR, false, false, true), r);
}

// The cone at a texel, near and far, and how much its shadow may blend with
// its neighbours' (texelsun.slang blendMain): none where the penumbra is
// under a texel wide at its blocker (contact: kept hard), all from 3 texels.
// tint: the glass's on its ray.
float fieldSunCone(float3 p, float3 n, float3 L, out float soft, out float3 tint) {
  const int3 tiles = fieldTileCount();
  const int steps = (tiles.x + tiles.y + tiles.z) * kFieldVoxels;
  const float R = asfloat(fieldTiles[9]);
  const SunReach r = fieldSunReach(p);
  const FieldHit h = fieldMarch(fieldSunOrigin(p, n), L, r.maxT, steps, tiles, R, false, false, true);
  tint = h.tint;
  const float near = fieldSunNearHit(h, r);
  const float width = min(R * h.visT, asfloat(fieldTiles[11])) * asfloat(fieldTiles[3]);  // metres
  soft = near < 1.0 ? saturate((width - kTexelMetres) / (2.0 * kTexelMetres)) : 1.0;
  return near > 0.0 ? near * fieldSunFar(r, p) : 0.0;
}

// Ray i of kSunRays at a texel, the same at every texel: the centres of a
// 3 x 3 grid over the square round the sun's disc and over the texel (-1..1
// across), the ray toward that point of the disc's square (its corners 0.94
// of the radius out) from that point of the texel.
float2 fieldSunJitter(uint i) { return (float2(float(i % 3u), float(i / 3u)) - 1.0) * (2.0 / 3.0); }

// Its near part (fieldSunNear): the far part is the texel's, once (fieldSunFar).
// tint: the glass's on it, the pane's image blurred over the ray's ninth of
// the disc's square (gPaneBlur), so the nine tile it: one soft projection of
// the pane, not nine sharp copies a little apart (jagged patches). glass:
// over the glass's disc (glass_sun_size, header word 15) instead of the sun's,
// for the cone's tint: a narrower blur keeps a stained window's panes apart.
float fieldSunRay(float3 p, float3 n, float3 L, uint i, out float3 tint, bool glass = false) {
  const float R = asfloat(fieldTiles[glass ? 15 : 9]);
  const float2 q = fieldSunJitter(i);
  const float3 u = normalize(cross(L, abs(L.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
  const float3 w = cross(L, u);
  const float3 d = normalize(L + (u * q.x + w * q.y) * R);
  const float3 t1 = normalize(cross(n, abs(n.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
  const float3 t2 = cross(n, t1);
  const int3 tiles = fieldTileCount();
  const int steps = (tiles.x + tiles.y + tiles.z) * kFieldVoxels;
  const SunReach r = fieldSunReach(p);
  gPaneBlur = R / 3.0;
  const FieldHit h = fieldMarch(fieldSunOrigin(p + (t1 * q.x + t2 * q.y) * (0.5 * kTexelMetres), n), d, r.maxT, steps, tiles, 0.0, false, false, true);
  gPaneBlur = 0.0;
  tint = h.tint;
  return fieldSunNearHit(h, r);
}

// One hard ray's (sun_shadow hard), and its tint.
float fieldSunHard(float3 p, float3 n, float3 L, out float3 tint) {
  const int3 tiles = fieldTileCount();
  const int steps = (tiles.x + tiles.y + tiles.z) * kFieldVoxels;
  const SunReach r = fieldSunReach(p);
  const FieldHit h = fieldMarch(fieldSunOrigin(p, n), L, r.maxT, steps, tiles, 0.0, false, false, true);
  tint = h.tint;
  const float near = fieldSunNearHit(h, r);
  return near > 0.0 ? near * fieldSunFar(r, p, true) : 0.0;
}

// The sun at p, near and far, whichever the mode, tinted by the glass on its way.
float3 fieldSun(float3 p, float3 n, float3 L) {
  const uint mode = fieldTiles[8];
  float3 tint;
  if (mode == 1u) {
    float soft;
    return fieldSunCone(p, n, L, soft, tint) * tint;
  }
  if (mode == 0u) return fieldSunHard(p, n, L, tint) * tint;
  const SunReach r = fieldSunReach(p);
  float3 sum = float3(0.0, 0.0, 0.0);
  float near = 0.0;
  for (uint i = 0u; i < kSunRays; ++i) {
    const float v = fieldSunRay(p, n, L, i, tint);
    near += v;
    sum += v * tint;
  }
  return near > 0.0 ? sum / float(kSunRays) * fieldSunFar(r, p) : float3(0.0, 0.0, 0.0);
}

// The sky's share at p on a face turned n (the leaves', the smoke's in Tier
// B): `rays` cosine-weighted rays off the face, the same at every point, each
// what the leaves and glass let through when it leaves the field or ends
// `reach` metres on above the tops, else nothing.
float fieldSkySeen(float3 p, float3 n, uint rays, float reachMetres) {
  const float3 o = fieldSunOrigin(p, n);
  const int3 tiles = fieldTileCount();
  const float3 D = float3(tiles * kFieldVoxels);
  const int steps = (tiles.x + tiles.y + tiles.z) * kFieldVoxels;
  const float reach = reachMetres / asfloat(fieldTiles[3]);
  const float3 tx = abs(n.y) < 0.99 ? normalize(cross(n, float3(0.0, 1.0, 0.0))) : float3(1.0, 0.0, 0.0);
  const float3 ty = cross(n, tx);
  float seen = 0.0;
  for (uint i = 0u; i < rays; ++i) {
    // Cosine-weighted: a golden-angle spiral over the disc, lifted.
    const float u = (float(i) + 0.5) / float(rays), r = sqrt(u), phi = float(i) * 2.3999632;
    const float3 d = tx * (r * cos(phi)) + ty * (r * sin(phi)) + n * sqrt(max(1.0 - u, 0.0));
    const FieldHit h = fieldMarch(o, d, reach, steps, tiles, 0.0);
    if (h.hit) continue;
    float exit = 1.0e30;
    [unroll] for (int a = 0; a < 3; ++a) {
      if (d[a] != 0.0) exit = min(exit, ((d[a] > 0.0 ? D[a] : 0.0) - o[a]) / d[a]);
    }
    if (exit <= reach || fieldAboveTops(o + d * reach)) seen += fieldPassOf(h);
  }
  return seen / float(rays);
}
