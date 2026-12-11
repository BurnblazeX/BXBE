// --- GI's surface cache lit: Tier B's bounce (gicommon.slang has the cache) ---
//
// After the texel cache's blend (texelsun.slang blendMain), which asked for
// the entries its texels read and wrote each texel's light (texelcache.slang):
//   pickMain: a thread a slot. One unasked for kGiKeep frames is emptied;
//     the rest are counted, their kept updates cut short when the field
//     changed, and listed when they're new or it's their slice of the frames
//     (giFlags' second byte: cvar gi_slices; kGiLeafSlices times that for a
//     face of leaves).
//   updateMain: kGiRays threads a listed entry, a cosine-weighted ray each
//     through the field (the sky's rays' way, texelsun.slang skyMain),
//     stratified, a 4 x 4 grid over the hemisphere and another over the face
//     for their origins, both turned each frame. A ray that leaves the field,
//     or ends its reach above the tops, sees the sky (V); one that hits brings
//     back the light leaving what it hit, through the leaves and glass it
//     crossed: the texel cache's texel there (its light word), else the hit
//     face's entry (asked for, if this entry is one a texel asked for: no
//     further, so the cache doesn't spread through the field); a hit within
//     kGiAOReach is also the AO's. A ray that starts in something solid says
//     nothing; an entry whose rays all do is buried. Their means are kept over
//     the last kGiHistory updates, cut short when an update strays far from
//     them (a torch lit or carried by). The sun's share is a hard ray from
//     each of the face's quarters, kept while nothing it depends on moves; the
//     lights at the face's middle are fresh each update. The light leaving
//     it: the face's albedo (fieldcommon.slang fieldAlbedo) / pi times the
//     sun, the sky's SH at the face times V, the lights and the bounce (physical: gi_strength is a gain on what the
//     texels show, texelsun.slang blendMain).
//     What moves is fresh each update, not kept: the sprites' cards on the
//     sun (lightCards from each quarter) and on the lights, and the cloud
//     spells' smoke (smokeSun on the sun, smokeSky on the sky and the
//     bounce: what comes from the hemisphere comes through it).
//     A ray that meets a sprite's card (giCardHit: upright at its feet, turned
//     to the ray's start, its frame's texel opaque) before anything else brings
//     back the card's light (cardsMain) times that texel: Bob blocks and
//     bounces. One that goes into leaves brings back, of what they stop
//     (1 - their share let through), the light leaving the leaves' face it
//     went in by: an entry of its own (gicommon.slang), lit as any with the
//     species' albedo. One that leaves through glass sees the sky tinted
//     (word 12), as the sun is.
//   leafAskMain: before pickMain, a thread a leaf quad (windcommon.slang)
//     within kGiLeafReach of the player and turned toward the camera (those
//     turned away are mostly inside the crown): each of its cells' faces asked for
//     (as a texel asks), so the leaves have their bounce to read (leaves.slang:
//     a corner's cell's entry).
//   cardsMain (in argsMain's group): each sprite card's light, 8 threads a
//     card: the sun (a hard ray from its chest, half of it on a card), the
//     sky (8 fixed cosine rays up from the chest, the SH round the card), the
//     lights (wrapped, as a sprite takes them) and the smoke on its way.

#include "texelparams.slang"
#include "fieldcommon.slang"
#include "skycommon.slang"
#include "smokecommon.slang"
[[vk::binding(25, 0)]] StructuredBuffer<float4> cards;
[[vk::binding(26, 0)]] Texture2DArray<float> sheetDist;
[[vk::binding(28, 0)]] Texture2DArray<float4> sheets;  // sRGB, read linear
#include "lightcards.slang"
// The rigs' posed faces, then their texels' light as rig.slang lightMain lit
// them this frame (render/rigs.h), and their skins.
[[vk::binding(35, 0)]] StructuredBuffer<float4> rigFaces;
[[vk::binding(36, 0)]] Texture2DArray<float4> rigSkins;  // sRGB, read linear
static const uint kRigLightAt = 6u * 1024u;  // rig.slang's

// Where a ray hit a rig's box (rigshadow.slang rigHit: the box, the face it
// went in by) at p: that face's texel on its own grid (as rig.slang fsMain
// finds it). 2: L the light leaving it, its skin's albedo / pi times its
// light (a light's cube: the albedo, unlit); 1: only its albedo and normal
// (its light isn't worked out: past kMaxRigTexels); 0: no face there.
uint rigHitLight(float3 p, uint box, uint face, out float3 L, out float3 albedo, out float3 n) {
  L = float3(0.0, 0.0, 0.0);
  albedo = L;
  n = float3(0.0, 1.0, 0.0);
  if (face > 5u) return 0u;
  const uint mask = uint(cards[box + 4u].y);
  if (((mask >> face) & 1u) == 0u) return 0u;
  const uint q = 6u * (uint(cards[box + 4u].x) + countbits(mask & ((1u << face) - 1u)));
  const float4 f0 = rigFaces[q], f1 = rigFaces[q + 1u], f2 = rigFaces[q + 2u], f3 = rigFaces[q + 3u], f4 = rigFaces[q + 4u],
               f5 = rigFaces[q + 5u];
  const float2 st = saturate(float2(dot(p - f0.xyz, f1.xyz) / max(dot(f1.xyz, f1.xyz), 1e-12),
                                    dot(p - f0.xyz, f2.xyz) / max(dot(f2.xyz, f2.xyz), 1e-12)));
  const float2 size = max(float2(max(abs(f3.x), abs(f3.y)), max(abs(f3.z), abs(f3.w))), float2(1.0, 1.0));
  const float2 tx = min(floor(st * size), size - 1.0);
  const float2 c = (tx + 0.5) / size;
  const float2 pixel = float2(f1.w, f2.w) + f3.xy * c.x + f3.zw * c.y;
  albedo = rigSkins.Load(int4(int2(floor(pixel)), int(f0.w), 0)).rgb;
  n = f4.xyz;
  if (f4.w > 1.5) {
    L = albedo;
    return 2u;
  }
  if (f4.w < 0.5) return 1u;
  L = albedo / kRigPi * rigFaces[kRigLightAt + uint(f5.w) + uint(tx.y) * uint(size.x) + uint(tx.x)].rgb;
  return 2u;
}
#define FIELD_LAMP_CARDS
#define FIELD_LAMP_SMOKE
#include "fieldlamp.slang"
#include "gicommon.slang"
#include "windcommon.slang"  // the leaf quads (sun set binding 13)

static const uint kGiRays = 16;       // a 4 x 4 grid (updateMain)
static const uint kGiHistory = 32;    // updates the means are kept over
static const uint kGiGroupEntries = 64u / kGiRays;  // updateMain's group: a thread a ray
static const uint kGiCut = kGiFadeIn; // updates kept when the field changes or an update strays (no dip at the texels)
static const float kGiReach = 32.0;   // metres: a ray this long above the tops sees the sky (texelsun.slang kSkyReach)

// A 2D point of R2 (fixed point), turned by shift: a Cranley-Patterson rotation a frame.
float2 giR2(uint i, uint shift) {
  return float2(float((i * 3242174889u + shift) >> 8), float((i * 2447445413u + shift * 0x9E3779B9u) >> 8)) / 16777216.0;
}

static const float kGiLeafReach = 32.0;  // metres from the player: farther leaves ask for nothing
static const uint kGiLeafSlices = 4;     // a face of leaves is lit this many times less often (there are as many as the rest)
static const uint kGiLeafCells = 256;    // the most cells of a quad asked for

[shader("compute")]
[numthreads(64, 1, 1)]
void leafAskMain(uint3 id: SV_DispatchThreadID) {
  const uint count = uint(leafCubes[3].x);
  if (id.x >= count) return;
  const float4 qa = leafQuadA(id.x), qb = leafQuadB(id.x);
  if (leafCubes[1].w > 0.5 && distance(qa.xyz, leafCubes[1].xyz) > kGiLeafReach + qb.x + qb.y) return;
  const uint face = uint(floor(qa.w)) / 4u;
  if (dot(kLeafNormals[face], leafCubes[2].xyz) > 0.25) return;
  const float3 out = kLeafNormals[face] * (kLeafCube * 0.5);
  // Its corners on the cells' middle plane: (-1, -1), (1, -1), (1, 1) along t1, t2.
  const float3 c0 = leafCorner(face, 0u, qb.xy) - out, c1 = leafCorner(face, 1u, qb.xy) - out,
               c2 = leafCorner(face, 2u, qb.xy) - out;
  const uint n1 = max(uint(round(2.0 * qb.x / kLeafCube)), 1u), n2 = max(uint(round(2.0 * qb.y / kLeafCube)), 1u);
  for (uint k = 0u; k < min(n1 * n2, kGiLeafCells); ++k) {
    const float i = float(k % n1) + 0.5, j = float(k / n1) + 0.5;
    const float3 p = qa.xyz + c0 + (c1 - c0) * (i / float(n1)) + (c2 - c1) * (j / float(n2));
    giAsk(giCellOf(p), face, 1u);
  }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void pickMain(uint3 id: SV_DispatchThreadID) {
  const uint s = id.x;
  if (s > params.giMask) return;
  const uint a = giAt(s);
  if (gi[a] == 0u) return;
  if (params.frame - gi[a + 1u] > kGiKeep && params.frame - gi[a + 2u] > kGiKeep) {
    for (uint i = 0u; i < kGiWords; ++i) gi[a + i] = 0u;
    return;
  }
  InterlockedAdd(gi[8], 1u);
  const uint w4 = gi[a + 4u];
  uint count = w4 >> 24;
  if ((params.flags & 2u) != 0u) {  // the field changed: its means cut short, its sun stale
    if (count > kGiCut) {
      count = kGiCut;
      gi[a + 4u] = (w4 & 0xFFFFFFu) | (count << 24);
    }
    gi[a + 9u] |= 2u;
  }
  uint slices = max((params.giFlags >> 8) & 0xFFu, 1u);
  const uint w3 = gi[a + 3u];
  const int3 cell = int3(int(w3 & 0xFFFFu) - 32768, int(w4 & 0xFFFFu) - 32768, int(w3 >> 16) - 32768);
  if (fieldIsLeaf(int3(floor(fieldLocal(giCellLow(cell) + 0.5 * giCellMetres()))))) slices *= kGiLeafSlices;
  if (count == 0u || (s + params.frame) % slices == 0u) {
    uint at;
    InterlockedAdd(gi[0], 1u, at);
    gi[16u + at] = s;
  }
}

groupshared float4 giCardLane[64];  // a card's thread: its sky ray's (w), the sun or the lights (rgb)

// The update's dispatch; and each card's light (cardsMain above), 8 threads a card.
[shader("compute")]
[numthreads(64, 1, 1)]
void argsMain(uint3 lid: SV_GroupThreadID) {
  const uint j = lid.x;
  if (j == 0u) {
    gi[4] = (gi[0] + kGiGroupEntries - 1u) / kGiGroupEntries;  // 16 threads an entry (updateMain)
    gi[5] = 1u;
    gi[6] = 1u;
    gi[9] = gi[0];
    gi[11] = params.giMask;
  }
  const uint c = j / 8u, r = j % 8u;
  const uint count = min(uint(cards[0].x + cards[0].z), kGiCards);  // the cards, then the rigs (rigshadow.slang)
  float4 lane = float4(0.0, 0.0, 0.0, 0.0);
  float3 chest = float3(0.0, 0.0, 0.0);
  const bool smoky = clouds.head.y > 0.5;
  if (c < count) {
    const uint cardCount = uint(cards[0].x);
    chest = c < cardCount ? cards[1u + 2u * c].xyz + float3(0.0, 0.5 * kFrame / kPixelsPerMetre, 0.0)
                          : cards[uint(cards[0].w) + 2u * (c - cardCount)].xyz;  // a rig's: its boxes' sphere's centre
    const float3 up = float3(0.0, 1.0, 0.0);
    const int3 tiles = fieldTileCount();
    const float3 D = float3(tiles * kFieldVoxels);
    const float3 o = fieldLocal(chest);
    if (all(o >= 0.0) && all(o < D)) {
      // Sky ray r: a fixed cosine-weighted direction (the same each frame: no history to smooth it).
      const float2 x = giR2(r, 0x9E3779B9u);
      const float rr = sqrt(x.x), phi = 6.2831853 * x.y;
      const float3 d = float3(rr * cos(phi), sqrt(max(1.0 - x.x, 0.0)), rr * sin(phi));
      const float reach = kGiReach / asfloat(fieldTiles[3]);
      const FieldHit h = fieldMarch(o, d, reach, (tiles.x + tiles.y + tiles.z) * kFieldVoxels, tiles, 0.0);
      if (!h.hit) {
        float exit = 1.0e30;
        [unroll] for (int ax = 0; ax < 3; ++ax) {
          if (d[ax] != 0.0) exit = min(exit, ((d[ax] > 0.0 ? D[ax] : 0.0) - o[ax]) / d[ax]);
        }
        if (exit <= reach || fieldAboveTops(o + d * reach)) lane.w = fieldPassOf(h);
      }
    } else {
      lane.w = 1.0;  // out of the field: open sky
    }
    const float3 L = params.sun.xyz;
    if (r == 0u && L.y > 0.0 && params.sunLight > 0.0) {
      float3 t;
      const float sv = fieldSunHard(chest, L, L, t) * (smoky ? smokeSun(chest, L) : 1.0);
      lane.rgb = skyLight(params.sunLight * 0.5) * t * sv;  // half: a card's mean cosine, wrapped
    }
    if (r == 1u && fieldLampList[0].x > 0.5) {
      gLampDisc = false;
      lane.rgb = fieldLampsAt(chest, float3(0.0, 0.0, 0.0), false, 1.0);  // wrapped all round: half each way
    }
  }
  giCardLane[j] = lane;
  GroupMemoryBarrierWithGroupSync();
  if (c >= count || r != 0u) return;
  float V = 0.0;
  for (uint k = 0u; k < 8u; ++k) V += giCardLane[c * 8u + k].w;
  V *= 0.125;
  if (smoky) V *= smokeSky(chest, float3(0.0, 1.0, 0.0), 4u, 0u, true, false, true);
  // The sky round an upright card: the SH's mean over its four sides.
  const float3 sky = 0.25 * (skyIrradiance(float3(1.0, 0.0, 0.0)) + skyIrradiance(float3(-1.0, 0.0, 0.0)) +
                             skyIrradiance(float3(0.0, 0.0, 1.0)) + skyIrradiance(float3(0.0, 0.0, -1.0)));
  const float3 E = giCardLane[c * 8u].rgb + giCardLane[c * 8u + 1u].rgb + sky * (kGiAmbient * V);
  const uint at = giCardAt(c);
  gi[at] = halfBits(E.r) | (halfBits(E.g) << 16);
  gi[at + 1u] = halfBits(E.b);
}

// The texel cache's slot for a key, or kGiNone (texeltable.slang's probing, not inserting).
uint giFindTexel(uint2 key) {
  for (uint i = 0u; i < 128u; ++i) {
    const uint s = (key.x + i) & params.mask;
    const uint check = table[texelRemap(s * 4u, TEXEL_SLOTS)];
    if (check == key.y) return s;
    if (check == 0u) break;
  }
  return kGiNone;
}

// The light leaving the face a ray hit at p (metres; face code f, normal n):
// the texel cache's texel there (terrain's, else a model's), else the face's
// entry (asked for when ask). false: nothing known yet.
bool giHitLight(float3 p, float3 n, uint f, bool ask, out float3 L) {
  L = float3(0.0, 0.0, 0.0);
  // The texel's centre (terrain.slang texelCentre): on the face's plane, the middle of its texel across it.
  const float3 onAxis = step(0.99, abs(n));
  const float3 across = (floor((p - n * (kTexelMetres * 0.01)) / kTexelMetres) + 0.5) * kTexelMetres;
  const float3 c = lerp(across, round(p / kTexelMetres) * kTexelMetres, onAxis);
  uint t = giFindTexel(texelKey(c, f));
  if (t == kGiNone) t = giFindTexel(texelKey(c, f + 8u));
  if (t != kGiNone) {
    L = rgbValue(table[texelRemap(params.data / 4u * 20u + t, TEXEL_SLOTS)]);
    return true;
  }
  const int3 cell = giCellOf(p - n * (giCellMetres() * 0.25));
  const uint s = ask ? giAsk(cell, f, 2u) : giFind(cell, f);
  if (s == kGiNone) return false;
  const uint a = giAt(s);
  if (!giLit(a)) return false;
  L = rgbValue(gi[a + 5u]);
  return true;
}

float giLuma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

// The nearest sprite card a ray from p (metres) along d meets within tMax:
// each upright at its feet, turned to p, showing the row p sees (as
// lightCards turns one to a light); a hit where its frame's texel is opaque.
// L the light leaving it there (the texel's albedo / pi times the card's
// light, cardsMain), t how far. false: none. Then the rigs' boxes
// (rigshadow.slang rigHit): the texel there as the rig lit it (rigHitLight),
// else its albedo / pi times the rig's light (its slot after the cards').
bool giCardHit(float3 p, float3 d, float tMax, out float3 L, out float t) {
  L = float3(0.0, 0.0, 0.0);
  t = tMax;
  const uint count = min(uint(cards[0].x), kGiCards);
  const float size = kFrame / kPixelsPerMetre;
  bool found = false;
  for (uint c = 0u; c < count; ++c) {
    const float4 feet = cards[1u + 2u * c];
    const float4 frame = cards[2u + 2u * c];
    const float2 to = p.xz - feet.xz;
    const float flat = length(to);
    if (flat < 1e-3) continue;
    const float3 toward = float3(to.x, 0.0, to.y) / flat;
    const float denom = dot(d, toward);
    if (denom > -1e-4) continue;  // going away from its face
    const float tc = dot(feet.xyz - p, toward) / denom;
    if (tc <= 0.0 || tc >= t) continue;
    const float3 at = p + d * tc;
    const float3 right = float3(toward.z, 0.0, -toward.x);
    const float u = dot(at - feet.xyz, right) / size + 0.5;
    const float v = (at.y - feet.y) / size + (kFrame - frame.w) / kFrame;
    const float2 q = float2(u, 1.0 - v) * kFrame;
    if (any(q < 0.0) || any(q >= kFrame)) continue;
    int row = int(frame.z);
    if (feet.w >= 0.0) {
      const int turn = int(round(atan2(to.x, to.y) / (kCardPi * 0.5)));
      row = kRowFor[(((int(feet.w) + turn) % 4) + 4) % 4];
    }
    const float4 texel = sheets.Load(int4(int2(int(frame.y), row) * int(kFrame) + int2(floor(q)), int(frame.x), 0));
    if (texel.a < 0.5) continue;
    const uint w = giCardAt(c);
    const float3 E = float3(halfValue(gi[w] & 0xFFFFu), halfValue(gi[w] >> 16), halfValue(gi[w + 1u] & 0xFFFFu));
    L = texel.rgb / kGiPi * E;
    t = tc;
    found = true;
  }
  float tr;
  float3 albedo;
  uint rig, box, face;
  if (cards[0].z > 0.5 && rigHit(p, d, t, tr, albedo, rig, box, face)) {
    float3 Lr, ar, nr;
    const uint known = rigHitLight(p + d * tr, box, face, Lr, ar, nr);
    if (known == 2u) {
      L = Lr;
    } else if (uint(cards[0].x) + rig < kGiCards) {
      const uint w = giCardAt(uint(cards[0].x) + rig);
      const float3 E = float3(halfValue(gi[w] & 0xFFFFu), halfValue(gi[w] >> 16), halfValue(gi[w + 1u] & 0xFFFFu));
      L = (known == 1u ? ar : albedo) / kGiPi * E;
    } else {
      L = float3(0.0, 0.0, 0.0);
    }
    t = tr;
    found = true;
  }
  return found;
}

// The surface an entry stands for, along its normal from o (a point's first
// voxel past its cell's face: fieldSunOrigin): the first air voxel from three
// quarters into the cell to a quarter past it, in voxels from o (kGiNoSurface:
// none, it's buried there). The texels that read the entry are on a surface
// in that range (gicommon.slang giBounceAt: the cell a quarter behind them),
// so a carpet a voxel thick on a floor lifts the floor's entry onto it, and
// something a quarter of a cell tall lowers its cell's onto it.
static const int kGiNoSurface = 0x7FFF;
int giSurface(float3 o, float3 n, int3 tiles) {
  const int gs = kFieldVoxels / kGridCells;
  for (int j = -(gs * 3) / 4; j <= gs / 4; ++j) {
    if (fieldDistance(int3(floor(o + n * float(j))), tiles) > 0.0) return j;
  }
  return kGiNoSurface;
}
// p (metres) moved onto the surface (giSurface), or as it is when there's none.
float3 giOnSurface(float3 p, float3 n, int3 tiles) {
  const int j = giSurface(fieldSunOrigin(p, n), n, tiles);
  return j == kGiNoSurface ? p : p + n * (float(j) * asfloat(fieldTiles[3]));
}

// A group's four entries' sums, a thread a ray (and the sun's rays and the
// lights spread over the first lanes): an entry's work in 16 short threads,
// not one long one (a few long ones would hold the frame up).
groupshared float4 giRayLight[64];  // a ray's bounce (rgb) and whether it counts (w)
groupshared float4 giRayMisc[64];   // its sky, its AO, whether it started inside; lanes 0-3: the cards on the quarter's sun (w)
groupshared float4 giRaySky[64];    // its sky's tint x it (rgb)
groupshared float3 giRayWay[64];    // its bounce's luminance along its way, over its cosine (the first moment's estimate)
groupshared float3 giLaneLamp[64];  // the lights this lane took (gLampFirst its index), summed by lane 0
groupshared float3 giCarried[4];    // an entry's carried light, fresh each update (lane 15's)
groupshared float4 giLaneSun[64];   // lanes 0-3: a quarter's sun (w) and tint x it (rgb); 5, 6: the smoke on the sun, the sky (w)

[shader("compute")]
[numthreads(64, 1, 1)]
void updateMain(uint3 id: SV_DispatchThreadID, uint3 lid: SV_GroupThreadID) {
  const uint e = id.x / kGiRays, i = id.x % kGiRays, base = lid.x - i;
  const bool live = e < gi[0];
  const uint slot = live ? gi[16u + e] : 0u;
  const uint a = giAt(slot);
  const uint w3 = live ? gi[a + 3u] : 0u, w4 = live ? gi[a + 4u] : 0u;
  const int3 cell = int3(int(w3 & 0xFFFFu) - 32768, int(w4 & 0xFFFFu) - 32768, int(w3 >> 16) - 32768);
  const uint face = (w4 >> 16) & 7u;
  uint count = w4 >> 24;
  const uint axis = face >> 1;
  const uint ua = axis == 0u ? 1u : 0u, va = axis == 2u ? 1u : 2u;
  float3 n = float3(0.0, 0.0, 0.0);
  n[axis] = (face & 1u) != 0u ? -1.0 : 1.0;
  float3 tx = float3(0.0, 0.0, 0.0), ty = float3(0.0, 0.0, 0.0);
  tx[ua] = 1.0;
  ty[va] = 1.0;
  const float g = giCellMetres();
  float3 mid = giCellLow(cell) + 0.5 * g;
  mid[axis] += n[axis] * 0.5 * g;
  const float voxel = asfloat(fieldTiles[3]);
  const int3 tiles = fieldTileCount();
  const float3 D = float3(tiles * kFieldVoxels);
  const float3 om = fieldSunOrigin(mid, n);
  const bool inField = all(om >= 0.0) && all(om < D);  // else nothing to march
  // A face of leaves (the cell behind it holds them): on its cell's face, not lifted.
  const bool leaf = live && inField && fieldIsLeaf(int3(floor(fieldLocal(mid - n * (g * 0.25)))));
  const int steps = (tiles.x + tiles.y + tiles.z) * kFieldVoxels;
  const float reach = kGiReach / voxel;
  // Whether the sun is taken again this update: a hard ray (fieldcommon.slang
  // fieldSunHard; the texels' shadows are soft, the bounce's needn't be: the
  // cone narrowed through a window and dimmed what came in) from the middles
  // of the face's quarters, the glass's tint coloured, weighted by what each gets through (a stained
  // window's patch bounces its colours). The same each time while nothing
  // moves (no noise to keep a mean of), so it's kept, and taken again only
  // when the sun store's epoch moved on (the sun turned, the field was
  // rebuilt) or the field changed (pickMain marks it): at once for a new
  // entry, else in a quarter of the updates.
  const float3 L = params.sun.xyz;
  const float nl = max(dot(n, L), 0.0);
  const uint w9 = live ? gi[a + 9u] : 0u, made = live ? gi[a + 11u] : 0u;
  const uint slices = max((params.giFlags >> 8) & 0xFFu, 1u);
  const bool retake = made == 0u || ((made != params.epoch + 1u || (w9 & 2u) != 0u) && ((params.frame / slices + slot) & 3u) == 0u);
  const uint lampGen = uint(fieldLampList[0].z), w15 = live ? gi[a + 15u] : 0u;
  const bool lampRetake = count == 0u || (w15 >> 16) != lampGen || ((params.frame / slices + slot) & 7u) == 0u;
  float4 lane = float4(0.0, 0.0, 0.0, 0.0);
  float4 rayLight = float4(0.0, 0.0, 0.0, 0.0), rayMisc = float4(0.0, 0.0, 0.0, 1.0), raySky = float4(0.0, 0.0, 0.0, 0.0);
  float3 rayWay = float3(0.0, 0.0, 0.0);
  float3 lampPart = float3(0.0, 0.0, 0.0);
  const bool smoky = clouds.head.y > 0.5;
  if (i == 5u || i == 6u) lane.w = 1.0;  // no smoke
  if (live && inField) {
    const bool ask = params.frame - gi[a + 1u] <= kGiKeep;  // a texel asked for it: its rays may ask for theirs
    const float3 origin = float3(asfloat(fieldTiles[0]), asfloat(fieldTiles[1]), asfloat(fieldTiles[2]));
    const uint shift = texelHash(uint3(gi[a], slot, 0u), face, 0x6B5EEDu);
    // The frame's turns of the two 4 x 4 grids, the hemisphere's and the face's.
    const float2 turn = giR2(params.frame, shift);
    const float2 spot = giR2(params.frame + 0x5A5Au, shift ^ 0xC2B2AE35u);
    // Ray i: its cell of the hemisphere's grid (cosine-weighted), from its own
    // cell of the face's (the cells paired by a fixed shuffle, 5 i + 3 mod 16).
    const float u = (float(i & 3u) + turn.x) * 0.25, v = (float(i >> 2) + turn.y) * 0.25;
    const uint k = (i * 5u + 3u) & 15u;
    const float r = sqrt(u), phi = 6.2831853 * v;
    const float3 d = tx * (r * cos(phi)) + ty * (r * sin(phi)) + n * sqrt(max(1.0 - u, 0.0));
    rayWay = d / max(sqrt(max(1.0 - u, 0.0)), 0.2);  // over its cosine, the grazing ones capped (noise)
    const float3 p = mid + tx * (((float(k & 3u) + spot.x) * 0.25 - 0.5) * g * 0.9) +
                     ty * (((float(k >> 2) + spot.y) * 0.25 - 0.5) * g * 0.9);
    float3 o = fieldSunOrigin(p, n);
    const int lift = leaf ? 0 : giSurface(o, n, tiles);
    o += n * float(lift == kGiNoSurface ? 0 : lift);
    if (all(o >= 0.0) && all(o < D)) {
      const FieldHit hit = fieldMarch(o, d, reach, steps, tiles, 0.0);
      // A sprite's card before what it hit (or the reach): that instead.
      float3 Lc;
      float tc;
      const bool card = giCardHit(origin + o * voxel, d, (hit.hit ? hit.t : reach) * voxel, Lc, tc);
      if (lift == kGiNoSurface || (hit.hit && hit.axis < 0)) {
        rayMisc.z = 1.0;  // it started in something solid
      } else if (card) {
        rayLight = float4(Lc, 1.0);
        rayMisc.y = min(tc / kGiAOReach, 1.0);
      } else {
        if (hit.hit) {
          float3 hn = float3(0.0, 0.0, 0.0);
          hn[hit.axis] = d[hit.axis] > 0.0 ? -1.0 : 1.0;
          const uint hf = uint(hit.axis) * 2u + (d[hit.axis] > 0.0 ? 1u : 0u);
          float3 Lh;
          if (giHitLight(origin + (o + d * hit.t) * voxel, hn, hf, ask, Lh)) {  // else nothing known there yet
            rayLight = float4(Lh * hit.tint * hit.pass, 1.0);
            rayMisc.y = min(hit.t * voxel / kGiAOReach, 1.0);
          }
        } else {
          rayLight.w = 1.0;
          rayMisc.y = 1.0;
          float exit = 1.0e30;
          [unroll] for (int ax = 0; ax < 3; ++ax) {
            if (d[ax] != 0.0) exit = min(exit, ((d[ax] > 0.0 ? D[ax] : 0.0) - o[ax]) / d[ax]);
          }
          if (exit <= reach || fieldAboveTops(o + d * reach)) {
            rayMisc.x = fieldPassOf(hit);
            raySky.rgb = hit.tint * hit.pass;
          }
        }
        // What the leaves it went into stopped: the light leaving their face.
        if (hit.leafed && hit.leafAxis >= 0 && hit.pass < 1.0 && rayLight.w > 0.0) {
          const int la = hit.leafAxis;
          float3 ln = float3(0.0, 0.0, 0.0);
          ln[la] = d[la] > 0.0 ? -1.0 : 1.0;
          float3 Ll;
          if (giHitLight(origin + (o + d * hit.leafT) * voxel, ln, uint(la) * 2u + (d[la] > 0.0 ? 1u : 0u), ask, Ll)) {
            rayLight.rgb += Ll * (1.0 - hit.pass);
          }
        }
      }
    }
    if (i < 4u && nl > 0.0 && L.y > 0.0 && params.sunLight > 0.0) {
      const float3 q = mid + tx * (((i & 1u) != 0u ? 0.25 : -0.25) * g) + ty * (((i >> 1) != 0u ? 0.25 : -0.25) * g);
      const float3 pq = leaf ? q : giOnSurface(q, n, tiles);
      if (retake) {
        float3 t;
        const float sv = fieldSunHard(pq, n, L, t);
        lane = float4(t * sv, sv);
      }
      // The cards on it, fresh (they move): lightCards toward a far point on the sun's way, as wide as the disc.
      if (anyCasters()) rayMisc.w = lightCards(pq, pq + L * 64.0, 64.0 * asfloat(fieldTiles[9]));
    }
    const float3 pm = leaf ? mid : giOnSurface(mid, n, tiles);
    // Tier B's lights at the face's middle, fresh, with the cards (one ray a light: averaged over updates).
    // Each lane takes every 16th light, from its own index: when the list
    // changed since they were taken (uploaded again: a light moved, came or
    // went, the field changed), for a new entry, and in an eighth of the
    // updates (the cards on them move); else as kept (word 14, 15). The
    // carried light isn't kept (it moves a texel at a time, and the rest
    // would be taken again each time): lane 15 takes it fresh each update.
    const int carried = int(fieldLampList[0].w) - 1;
    if (fieldLampList[0].x > 0.5 && lampRetake) {
      gLampDisc = false;
      gLampFirst = int(i);
      gLampStride = int(kGiRays);
      gLampSkip = carried;
      lampPart = fieldLampsAt(pm, n, anyCasters());
    }
    if (i == kGiRays - 1u) {
      float3 c = float3(0.0, 0.0, 0.0);
      if (carried >= 0) {
        gLampDisc = false;
        gLampFirst = carried;
        gLampStride = 1 << 20;
        gLampSkip = -1;
        c = fieldLampsAt(pm, n, anyCasters());
      }
      giCarried[lid.x / kGiRays] = c;
    }
    if (i == 5u && smoky && L.y > 0.0) lane.w = smokeSun(pm + n * 0.01, L);
    if (i == 6u && smoky) lane.w = smokeSky(pm + n * 0.01, n, 8u, params.frame);
  }
  giRayLight[lid.x] = rayLight;
  giRayWay[lid.x] = rayWay * dot(rayLight.rgb, float3(0.2126, 0.7152, 0.0722));
  giRayMisc[lid.x] = rayMisc;
  giRaySky[lid.x] = raySky;
  giLaneSun[lid.x] = lane;
  giLaneLamp[lid.x] = lampPart;
  GroupMemoryBarrierWithGroupSync();
  if (!live || i != 0u) return;
  if (!inField) {
    gi[a + 9u] = 1u;
    gi[a + 11u] = 0u;  // its sun taken again once it's lit
    gi[a + 4u] = (w4 & 0xFFFFFFu) | (max(count, 1u) << 24);
    return;
  }
  float3 bounce = float3(0.0, 0.0, 0.0), skyTinted = float3(0.0, 0.0, 0.0), way = float3(0.0, 0.0, 0.0);
  float seen = 0.0, ao = 0.0, valid = 0.0, inside = 0.0;
  for (uint j = 0u; j < kGiRays; ++j) {
    const float4 l = giRayLight[base + j], m = giRayMisc[base + j];
    bounce += l.rgb;
    valid += l.w;
    seen += m.x;
    ao += m.y;
    inside += m.z;
    skyTinted += giRaySky[base + j].rgb;
    way += giRayWay[base + j];
  }
  const float cardSun = 0.25 * (giRayMisc[base].w + giRayMisc[base + 1u].w + giRayMisc[base + 2u].w + giRayMisc[base + 3u].w);
  const float smokeS = giLaneSun[base + 5u].w, smokeK = giLaneSun[base + 6u].w;
  if (valid <= 0.0) {
    // Buried: read by nobody, lit again in its slice. Else nothing it sees is
    // known yet (the entries it asked for are lit next frame): as it was.
    if (inside >= float(kGiRays)) {
      gi[a + 9u] = 1u;
      gi[a + 11u] = 0u;
      gi[a + 4u] = (w4 & 0xFFFFFFu) | (max(count, 1u) << 24);
    }
    return;
  }
  const uint w6 = gi[a + 6u], w7 = gi[a + 7u], w8 = gi[a + 8u];
  const float3 bounceWas = float3(halfValue(w6 & 0xFFFFu), halfValue(w6 >> 16), halfValue(w7 & 0xFFFFu));
  const float3 bounceNow = bounce * (kGiPi / valid) * smokeK;  // through the smoke over it
  // Two updates in a row far off the mean the same way (4 sigma, and a
  // quarter of it: a torch lit or carried by, a door opened) cut the history
  // short, so the bounce follows in a few updates and is steady the rest of
  // the time; one alone is the noise's (a few rays that found a small bright
  // patch), and cutting on it would make the bounce boil.
  const float y = giLuma(bounceNow), m = giLuma(bounceWas), m2 = asfloat(gi[a + 10u]);
  uint strayed = 0u;  // 4 up, 8 down (word 9's bits 2 and 3)
  if (count > 0u) {
    const float dy = y - m;
    if (dy * dy > 4.0 * max(m2 - m * m, 0.0) + 0.01 * m * m + 1e-6) strayed = dy > 0.0 ? 4u : 8u;
    if (count > kGiCut && (strayed & w9) != 0u) count = kGiCut;
  }
  const uint was = count;
  count = min(count + 1u, kGiHistory);
  const float w = was == 0u ? 1.0 : 1.0 / float(count);
  const float3 bounceNew = lerp(bounceWas, bounceNow, w);
  const float V = lerp(halfValue(w7 >> 16), seen / valid, w);
  // The sky's tint through glass: its rays' mean, eased as V is.
  const uint w12 = gi[a + 12u];
  const float3 skyWas = was == 0u ? float3(1.0, 1.0, 1.0) : float3(float(w12 & 255u), float((w12 >> 8) & 255u), float((w12 >> 16) & 255u)) / 255.0;
  const float3 skyTint = lerp(skyWas, seen > 0.0 ? saturate(skyTinted / seen) : skyWas, w);
  const float aoNew = lerp(float(w8 >> 16) / 65535.0, ao / valid, w);
  float sunV = float(w8 & 0xFFFFu) / 65535.0;
  float3 tint = float3(float((w9 >> 8) & 255u), float((w9 >> 16) & 255u), float(w9 >> 24)) / 255.0;
  if (retake) {
    float3 tints = float3(0.0, 0.0, 0.0);
    sunV = 0.0;
    for (uint q = 0u; q < 4u; ++q) {
      tints += giLaneSun[base + q].rgb;
      sunV += giLaneSun[base + q].w;
    }
    tint = sunV > 0.0 ? tints / sunV : float3(1.0, 1.0, 1.0);
    sunV *= 0.25;
    gi[a + 11u] = params.epoch + 1u;
  }
  const uint3 tq = uint3(round(saturate(tint) * 255.0));
  gi[a + 9u] = (tq.x << 8) | (tq.y << 16) | (tq.z << 24) | strayed;  // not buried, the sun not stale
  float3 lamp = float3(0.0, 0.0, 0.0);
  if (lampRetake) {
    for (uint j = 0u; j < kGiRays; ++j) lamp += giLaneLamp[base + j];
    gi[a + 14u] = halfBits(lamp.r) | (halfBits(lamp.g) << 16);
    gi[a + 15u] = halfBits(lamp.b) | (lampGen << 16);
  } else {
    const uint w14 = gi[a + 14u];
    lamp = float3(halfValue(w14 & 0xFFFFu), halfValue(w14 >> 16), halfValue(w15 & 0xFFFFu));
  }
  lamp += giCarried[lid.x / kGiRays];
  const float3 E = skyLight(params.sunLight * nl) * tint * (sunV * cardSun * smokeS) +
                   skyIrradiance(n) * (kGiAmbient * V * smokeK) * skyTint + lamp + bounceNew;
  // The albedo of what's just under the surface at the middle (a carpet's, not the floor's under it); leaves' their species'.
  const int at = leaf ? kGiNoSurface : giSurface(om, n, tiles);
  const int3 under = at == kGiNoSurface ? int3(floor(fieldLocal(mid - n * (g * 0.25)))) : int3(floor(om + n * (float(at) - 1.0)));
  const float3 albedo = leaf ? fieldLeafAlbedo(under) : fieldAlbedo(under, face);
  gi[a + 5u] = rgbBits(albedo / kGiPi * E);
  gi[a + 6u] = halfBits(bounceNew.r) | (halfBits(bounceNew.g) << 16);
  gi[a + 7u] = halfBits(bounceNew.b) | (halfBits(V) << 16);
  gi[a + 8u] = uint(round(saturate(sunV) * 65535.0)) | (uint(round(saturate(aoNew) * 65535.0)) << 16);
  gi[a + 10u] = asuint(was == 0u ? y * y : lerp(m2, y * y, w));
  const uint3 sq = uint3(round(saturate(skyTint) * 255.0));
  gi[a + 12u] = sq.x | (sq.y << 8) | (sq.z << 16);
  // The bounce's way (gicommon.slang word 13): the first moment's, eased as the bounce is.
  const float wl = length(way);
  if (wl > 1e-6) {
    const uint w13 = gi[a + 13u];
    const float3 wasWay = w13 != 0u && was != 0u ? giDirValue(w13) : way / wl;
    const float3 wayNew = lerp(wasWay, way / wl, w);
    if (dot(wayNew, wayNew) > 1e-8) gi[a + 13u] = giDirBits(wayNew);
  }
  gi[a + 4u] = (gi[a + 4u] & 0xFFFFFFu) | (count << 24);
}

// --- PBR's reflections (pbr.slang): a ray a smooth texel, after the blend ---
// A thread a listed texel whose surface (its slot's surface words) is
// smoother than kReflectRoughEnd: one ray along R (the bumped normal's, from
// the texel's centre to the camera) through the field, out to its edge.
// WebBXB's (gpu/shade.js traceRecord, gpu/volume.js hitSurfaceTSL): what it
// hits is read and lit on the spot, so a reflection shows the surface whether
// or not it's on screen. Its texel: a block's part's material (the field's
// cells word, fieldSurfaceAt) and its art at the face's texel (the art is laid
// out in world space: the face's direction picks the layer, its place in the
// tile the texel), or a model's face (modelHitFace: the solid faces by tile)
// and its pixel; its _n and _s with it. Its light (reflectHitLight): the sun
// by a hard march (the glass's tint, the cards, the smoke), the sky at the
// bumped normal through GI's entry there (V, asked for while GI runs; else a
// few rays), its bounce, Tier B's lights; the albedo / pi times that. A rough
// hit the texel cache holds takes its light word instead (lit as on screen:
// soft shadows, the lamps' lanes). A smooth hit reflects in turn, up to
// kReflectSurfaces surfaces (WebBXB's nestedReflect: each keeps its diffuse
// share, passes on F of the next). A hit it can't read (no art) brings back
// what GI knows there (giHitLight), else its albedo in the ambient's floor.
// Through the leaves and glass it crossed; out of the field, the sky's view.
// Times F and the ray's share (the rough band's rest is the blend's ambient),
// into the slot's colour: after the blend wrote the light leaving the texel
// (texelsun.slang), so what the rays of GI and of other reflections read never has it.
[[vk::binding(29, 0)]] StructuredBuffer<int4> modelQuads;  // model.slang's quads
[[vk::binding(30, 0)]] StructuredBuffer<uint> modelHits;   // the solid ones by tile (render/terrain.cpp writeModelHits)
[[vk::binding(31, 0)]] Texture2DArray<float4> hitArt;      // the terrain art (terrain.slang art)
[[vk::binding(32, 0)]] Texture2DArray<float4> hitArtMaps;  // its _n at 2 x layer, _s after
[[vk::binding(33, 0)]] Texture2DArray<float4> hitAtlas;    // the model atlas (model.slang atlas)
[[vk::binding(34, 0)]] Texture2DArray<float4> hitAtlasMaps;

static const uint kReflectSurfaces = 2;  // WebBXB's DEFAULT_REFLECT_BOUNCES: the reflection and one in it

float3 reflectFloor(float3 n) { return skyIrradiance(n) * (((params.giFlags & 1u) != 0u ? params.giFloor : params.sun.w) / kGiPi); }

// The art's pixel for texel t of face d (terrain.slang artPixel, the same).
int2 hitArtPixel(int2 t, uint d) {
  const int last = kTexelCount - 1;
  switch (d) {
    case 0: return int2(last - t.y, last - t.x);
    case 1: return int2(t.y, last - t.x);
    case 2: return int2(t.x, t.y);
    case 3: return int2(t.x, last - t.y);
    case 4: return int2(t.x, last - t.y);
    default: return int2(last - t.x, last - t.y);
  }
}

uint modelHitHash(int3 t) { return (uint(t.x) * 73856093u) ^ (uint(t.y) * 19349663u) ^ (uint(t.z) * 83492791u); }

// The solid model face of direction d (+x -x +y -y +z -z) holding world
// texel m (inside its cube), from the faces listed under m's tile; the
// nearest when the march's voxel sits a texel off a thin cube (WebBXB's). -1: none.
int modelHitFace(int3 m, uint d) {
  const uint cap = modelHits[0];
  if (cap == 0u) return -1;
  const float U = float(kTexelCount);
  const int3 tile = int3(floor((float3(m) + 0.5 * U) / U));
  const uint key0 = (uint(tile.x + 32768) & 0xFFFFu) | ((uint(tile.z + 32768) & 0xFFFFu) << 16);
  const uint key1 = (uint(tile.y + 32768) & 0xFFFFu) | 0x80000000u;
  uint h = modelHitHash(tile) & (cap - 1u);
  for (uint i = 0u; i < 64u; ++i) {
    const uint e = 1u + 4u * h;
    const uint k1 = modelHits[e + 1u];
    if (k1 == 0u) return -1;
    if (k1 == key1 && modelHits[e] == key0) {
      int best = -1;
      float bestD = 1.5;  // farther than this: not this face
      const uint first = modelHits[e + 2u], count = modelHits[e + 3u];
      for (uint j = 0u; j < count; ++j) {
        const int q = int(modelHits[first + j]);
        const int4 q0 = modelQuads[4 * q];
        if (uint(q0.w & 7) != d) continue;
        const int3 lo = q0.xyz, hi = modelQuads[4 * q + 1].xyz - 1;
        const float dd = length(float3(max(lo - m, int3(0, 0, 0)) + max(m - hi, int3(0, 0, 0))));
        if (dd < bestD) {
          bestD = dd;
          best = q;
          if (dd < 0.5) break;
        }
      }
      return best;
    }
    h = (h + 1u) & (cap - 1u);
  }
  return -1;
}

// What a reflection hit: its albedo (linear), its _n and _s texels and the
// art's frame on the face. known false: nothing to read there.
struct HitSurface {
  bool known;
  bool model;  // a model's face (the texel cache keys it face + 8)
  float3 albedo;
  float4 nm, sm;
  float3 T, B;
};

// The surface at the texel centred c (world) on face hn of local voxel v.
HitSurface hitSurface(float3 c, float3 hn, int3 v) {
  HitSurface s;
  s.known = false;
  s.model = false;
  s.albedo = float3(0.0, 0.0, 0.0);
  s.nm = float4(0.5, 0.5, 1.0, 1.0);
  s.sm = float4(0.0, 0.04, 0.0, 0.0);
  s.T = float3(1.0, 0.0, 0.0);
  s.B = float3(0.0, 1.0, 0.0);
  const uint f = faceCode(hn);
  bool models;
  const uint slot = fieldSurfaceAt(v, models);
  if (slot != 0u) {
    // A block's part: its face's layer, the texel at its place in the tile (terrain_mesh.cpp: ab along the face's tangents).
    const int layer = int(fieldSurfaceLayer(slot, f));
    const uint axis = f >> 1;
    const uint t1 = axis == 0u ? 1u : 0u, t2 = axis == 2u ? 1u : 2u;
    const float block = kTexelMetres * kTexels;
    const float2 ab = frac(float2(c[t1], c[t2]) / block + 0.5);
    const int2 pixel = hitArtPixel(int2(floor(clamp(ab, 0.0, 0.99999) * kTexels)), f);
    s.albedo = hitArt.Load(int4(pixel, layer, 0)).rgb;
    s.nm = hitArtMaps.Load(int4(pixel, 2 * layer, 0));
    s.sm = hitArtMaps.Load(int4(pixel, 2 * layer + 1, 0));
    pbrBoxFrame(f, hn, s.T, s.B);
    s.known = true;
    return s;
  }
  if (!models) return s;
  // A model's cube: the texel inside it behind the face, its face's pixel map (model.slang modelPixel; the first frame).
  float3 q = c / kTexelMetres;
  const uint axis = f >> 1;
  q[axis] = round(q[axis]) - hn[axis] * 0.5;
  const int3 m = int3(floor(q));
  const int k = modelHitFace(m, f);
  if (k < 0) return s;
  const int4 q1 = modelQuads[4 * k + 1], q2 = modelQuads[4 * k + 2], q3 = modelQuads[4 * k + 3];
  int2 px = int2(q2.y + q2.z * m[q2.x], q3.x + q3.y * m[q2.w]);
  const int wrap = (q1.w >> 24) & 255;
  if (wrap > 0) px = ((px % wrap) + wrap) % wrap;
  const int2 pixel = q3.zw + px;
  const float4 a = hitAtlas.Load(int4(pixel, 0, 0));
  if (a.a < 1.0 / 255.0) return s;  // a hole in its texture
  s.albedo = a.rgb;
  s.nm = hitAtlasMaps.Load(int4(pixel, 0, 0));
  s.sm = hitAtlasMaps.Load(int4(pixel, 1, 0));
  s.T = float3(0.0, 0.0, 0.0);
  s.B = float3(0.0, 0.0, 0.0);
  s.T[q2.x] = q2.z >= 0 ? 1.0 : -1.0;
  s.B[q2.w] = q3.y >= 0 ? -1.0 : 1.0;
  s.known = true;
  s.model = true;
  return s;
}

// The light reaching a hit's texel centred c on face n (geometric), turned nS
// by its bumps, ao its art's: the sun, the sky, the bounce, the lights (GI's
// entry's terms, at the texel and its own normal).
float3 reflectHitLight(float3 c, float3 n, float3 nS, float ao) {
  float3 E = float3(0.0, 0.0, 0.0);
  const float3 L = params.sun.xyz;
  if (dot(n, L) > 0.0 && L.y > 0.0 && params.sunLight > 0.0) {
    float3 t;
    float v = fieldSunHard(c, n, L, t);
    if (v > 0.0 && clouds.head.y > 0.5) v *= smokeSun(c + n * 0.01, L);
    if (v > 0.0 && anyCasters()) v *= lightCards(c, c + L * 64.0, 64.0 * asfloat(fieldTiles[9]));
    E += skyLight(params.sunLight * max(dot(nS, L), 0.0)) * t * v;
  }
  // The sky, occluded as GI's entry there sees it (asked for), with its bounce; without one, a few rays of its own.
  float V = -1.0;
  const bool giOn = (params.giFlags & 1u) != 0u;
  if (giOn) {
    const uint s = giAsk(giCellOf(c - n * (giCellMetres() * 0.25)), faceCode(n), 2u);
    if (s != kGiNone && giLit(giAt(s))) {
      const uint a = giAt(s);
      const uint w6 = gi[a + 6u], w7 = gi[a + 7u];
      E += float3(halfValue(w6 & 0xFFFFu), halfValue(w6 >> 16), halfValue(w7 & 0xFFFFu));
      V = halfValue(w7 >> 16);
    }
  }
  if (V < 0.0) V = fieldSkySeen(c, n, 4u, kGiReach);
  if (clouds.head.y > 0.5) V *= smokeSky(c + n * 0.01, n, 4u, params.frame);
  E += skyIrradiance(nS) * (kGiAmbient * ao * lerp(giOn ? params.giFloor : params.sun.w, 1.0, V));
  if (fieldLampList[0].x > 0.5) {
    gLampDisc = false;
    gLampMarchMost = true;
    E += fieldLampsAt(c, nS, anyCasters());
    gLampMarchMost = false;
  }
  return E;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void reflectMain(uint3 id: SV_DispatchThreadID) {
  if (id.x >= list[0]) return;
  const uint e = 8u + id.x * 5u;
  const uint slot = list[e];
  const uint sa = (params.mask + 1u) * 28u + slot * 4u;
  const uint sw = table[texelRemap(sa + 1u, TEXEL_SLOTS)];
  const float rough = float((sw >> 24) & 127u) / 127.0;
  if (sw == 0u || rough * rough >= kReflectRoughEnd) return;
  // A debug view in the blend (sky_view, gi_view, pbr_view's normals, specular or mirror light): left as it showed it.
  const uint view = (params.flags >> 6) & 3u;
  if ((params.flags & (28u | 256u)) != 0u || (params.giFlags & 6u) != 0u || view == 1u || view == 2u) return;
  const float3 c = float3(asfloat(list[e + 1u]), asfloat(list[e + 2u]), asfloat(list[e + 3u]));
  const uint w = list[e + 4u];
  const float3 n = normalize(float3(snormOf(w), snormOf(w >> 8), snormOf(w >> 16)));
  const Pbr p = pbrFromBits(table[texelRemap(sa, TEXEL_SLOTS)], sw, n, normalize(sky.camera.xyz - c));
  const float share = pbrRayShare(p);
  if (share <= 0.0) return;
  const int3 tiles = fieldTileCount();
  const float3 D = float3(tiles * kFieldVoxels);
  const bool giOn = (params.giFlags & 1u) != 0u;
  float3 r = pbrReflect(p, n);
  float3 o = fieldSunOrigin(c, n);
  float3 L = float3(0.0, 0.0, 0.0), thr = float3(1.0, 1.0, 1.0);
  for (uint b = 0u; b < kReflectSurfaces; ++b) {
    // As far as the field goes: a reach short of it ended rays bound for a tall
    // wall's upper part under its tops, and they took the ambient's floor (black).
    float exit = 1.0e30;
    [unroll] for (int a = 0; a < 3; ++a) {
      if (r[a] != 0.0) exit = min(exit, ((r[a] > 0.0 ? D[a] : 0.0) - o[a]) / r[a]);
    }
    const FieldHit h = fieldMarch(o, r, max(exit, 0.0), (tiles.x + tiles.y + tiles.z) * kFieldVoxels, tiles, 0.0);
    // A rig nearer than what the field holds (they aren't in it): its texel as
    // lit this frame (rigHitLight), else lit here, else its albedo in the floor.
    if (cards[0].z > 0.5) {
      const float3 wo = fieldWorld(o);
      float tr;
      float3 ra;
      uint rr, rb, rf;
      if (rigHit(wo, r, (h.hit ? h.t : max(exit, 0.0)) * asfloat(fieldTiles[3]), tr, ra, rr, rb, rf)) {
        const float3 at = wo + r * tr;
        float3 Lr, ar, nr;
        const uint known = rigHitLight(at, rb, rf, Lr, ar, nr);
        if (known == 1u) Lr = ar / kGiPi * reflectHitLight(at, nr, nr, 1.0);
        else if (known == 0u) Lr = ra * reflectFloor(-r);
        L += thr * Lr;
        break;
      }
    }
    if (!h.hit) {
      L += thr * skyRadiance(r, false) * fieldThroughOf(h);  // out of the field
      break;
    }
    if (h.axis < 0) {
      if (b == 0u) return;  // it started inside: nothing to say
      break;
    }
    float3 hn = float3(0.0, 0.0, 0.0);
    hn[h.axis] = r[h.axis] > 0.0 ? -1.0 : 1.0;
    const uint f = faceCode(hn);
    // The hit's texel centre (terrain.slang texelCentre: across the face, its middle; on the face's plane).
    const float3 ph = fieldWorld(o + r * h.t);
    const float3 axisM = step(0.99, abs(hn));
    const float3 hc = lerp((floor((ph - hn * (kTexelMetres * 0.01)) / kTexelMetres) + 0.5) * kTexelMetres,
                           round(ph / kTexelMetres) * kTexelMetres, axisM);
    const float3 through = fieldThroughOf(h);
    const HitSurface s = hitSurface(hc, hn, h.voxel);
    if (!s.known) {
      float3 Lh;
      if (!giHitLight(ph, hn, f, giOn, Lh)) Lh = fieldAlbedo(h.voxel, f) * reflectFloor(hn);
      L += thr * Lh * through;
      break;
    }
    const Pbr q = pbrAt(hn, s.T, s.B, s.nm, s.sm, s.albedo, -r);
    const float wq = pbrRayShare(q);
    float3 base;
    const uint t = wq > 0.0 ? kGiNone : giFindTexel(texelKey(hc, f + (s.model ? 8u : 0u)));
    if (t != kGiNone) {
      base = rgbValue(table[texelRemap(params.data / 4u * 20u + t, TEXEL_SLOTS)]);  // a rough texel the cache holds: lit as it's seen
    } else {
      base = s.albedo / kGiPi * reflectHitLight(hc, hn, q.n, q.ao);
    }
    base *= through;
    if (wq <= 0.0 || b + 1u == kReflectSurfaces) {
      L += thr * base;
      break;
    }
    // Smooth: its diffuse share, and F of what it reflects in turn.
    L += thr * base * lerp(float3(1.0, 1.0, 1.0), q.kd, wq);
    thr *= q.F * wq * through;
    r = pbrReflect(q, hn);
    o = fieldSunOrigin(hc, hn);
  }
  const float3 add = p.F * share * L;
  if (!any(add > 0.0)) return;
  const uint d = params.data + slot * 4u;
  const uint w0 = table[texelRemap(d, TEXEL_SLOTS)], w1 = table[texelRemap(d + 1u, TEXEL_SLOTS)];
  const float3 base = float3(halfValue(w0 & 0xFFFFu), halfValue(w0 >> 16), halfValue(w1 & 0xFFFFu)) + add;
  table[texelRemap(d, TEXEL_SLOTS)] = halfBits(base.r) | (halfBits(base.g) << 16);
  table[texelRemap(d + 1u, TEXEL_SLOTS)] = halfBits(base.b) | (w1 & 0xFFFF0000u);
}

// --- Mirror light (render/mirrors.h, mirrorcommon.slang): each mirror texel's own terms ---
//
// What a mirror texel sends doesn't hang on who receives it: its Fresnel at
// the light's angle (its own _s: F0 or a metal's), its smoothness (its _s
// red past 128, mirrorShare: a rough texel scatters, it doesn't mirror), where its bumped
// normal sends the light and the shadow on its way to the light (the sun's
// as the texel cache's sun, near and far, and the cards; a light's as Tier
// B's lights', its cone to the flame, and the cards). A thread a packed
// mirror texel works them out each frame, at its centre, before the texel
// cache's texels gather them (texellamp.slang mirrorLightAt), so a receiver
// marches only its own leg to the mirror. A texel that sends nothing keeps 0.
#include "mirrorcommon.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void mirrorCacheMain(uint3 id: SV_DispatchThreadID) {
  const uint count = uint(mirrors[0].x);
  if (id.x >= uint(mirrors[0].y)) return;
  // Its rectangle: their first texels rise in the list's order.
  uint r = 0u;
  for (uint k = 1u; k < count; ++k) {
    if (uint(mirrors[kMirrorHeader + 4u * k + 2u].w) <= id.x) r = k;
  }
  const MirrorRect m = mirrorRect(r);
  const uint local = id.x - m.base;
  const uint iv = local / m.nu, iu = local - iv * m.nu;
  float3 h;
  h[m.axis] = m.plane;
  h[m.ua] = m.uv.x + (float(iu) + 0.5) * kTexelMetres;
  h[m.va] = m.uv.y + (float(iv) + 0.5) * kTexelMetres;
  uint words[kMirrorWords];
  for (uint k = 0u; k < kMirrorWords; ++k) words[k] = 0u;
  // The sun's terms in this texel's slice of the list's (render/terrain_mirrors.cpp: 1 all of them, the list
  // changed or the field did); else kept as they were. The lights' every frame (they move).
  const uint slices = max(uint(mirrors[0].z), 1u);
  const bool sunNow = id.x % slices == params.frame % slices;
  if (!sunNow) words[0] = mirrorCache[id.x * kMirrorWords], words[1] = mirrorCache[id.x * kMirrorWords + 1u];
  const HitSurface s = hitSurface(h, m.n, int3(floor(fieldLocal(h - m.n * (0.5 * asfloat(fieldTiles[3]))))));
  if (s.known) {
    const Pbr p = pbrAt(m.n, s.T, s.B, s.nm, s.sm, s.albedo, m.n);
    const float smooth = mirrorShare(p.rough);
    const float alpha = pbrAlpha(p);
    if (smooth > 0.0) {
      const float3 L = params.sun.xyz;
      const float lb = dot(L, p.n);
      if (sunNow && (m.mask & kMirrorSunBit) != 0u && lb > 0.0 && dot(L, m.n) > 0.0) {
        const float3 F = p.f0 + (1.0 - p.f0) * pow(1.0 - lb, 5.0);
        const float R = asfloat(fieldTiles[9]);
        float3 vis = fieldSun(h, m.n, L);
        if (any(vis > 0.0) && anyCasters()) vis *= lightCards(h, h + L * 64.0, 64.0 * R);
        words[0] = rgbBits(F * smooth * vis);
        words[1] = mirrorLobeBits(p.n * (2.0 * lb) - L, max(alpha, max(2.0 * R, kPbrMinAlpha)));
      }
      for (uint j = 0u; j < kMirrorLights; ++j) {
        const int li = mirrorLightRow(j);
        if (li < 0 || (m.mask & (1u << j)) == 0u) continue;
        const float4 a = fieldLampList[1 + 3 * li], b = fieldLampList[2 + 3 * li];
        const float3 to = a.xyz - h;
        const float d = max(length(to), 1e-4);
        const float3 l = to / d;
        const float ll = dot(l, p.n);
        if (ll <= 0.0 || dot(l, m.n) <= 0.0 || d >= b.w) continue;
        const float3 F = p.f0 + (1.0 - p.f0) * pow(1.0 - ll, 5.0);
        float3 vis = fieldLampShadow(h, m.n, a.xyz, a.w);
        if (any(vis > 0.0) && anyCasters()) vis *= lightCards(h, a.xyz, a.w);
        words[2u + 2u * j] = rgbBits(F * smooth * vis);
        words[3u + 2u * j] = mirrorLobeBits(p.n * (2.0 * ll) - l, max(alpha, max(a.w / d, kPbrMinAlpha)));
      }
    }
  }
  for (uint k = 0u; k < kMirrorWords; ++k) mirrorCache[id.x * kMirrorWords + k] = words[k];
}
