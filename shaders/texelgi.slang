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

#ifdef TIER_A
// On the RT cores: four times the rays an update and a quarter of the updates kept (taken oftener
// too: renderer.cpp kGiHzHardware), so a carried torch's bounce follows it, not trails it, and the
// bounce wanders less (32 rays: a third more in a second's drift, blotches on open floors). Its
// means never keep enough updates for the 4-ray ones (kGiLightAfter).
static const uint kGiRays = 64;       // a 16 x 4 grid (updateMain)
static const uint kGiHistory = 8;     // updates the means are kept over
#else
static const uint kGiRays = 16;       // a 4 x 4 grid (updateMain)
static const uint kGiHistory = 32;    // updates the means are kept over
#endif
static const uint kGiGroupEntries = 64u / kGiRays;  // updateMain's group: a thread a ray
static const uint kGiLightAfter = 16;  // updates an entry keeps before it may go down to 4 rays ...
static const float kGiLightNoise = 0.5; // ... while an update's spread is under this share of its mean
static const uint kGiCut = kGiFadeIn; // updates kept when the field changes or an update strays (no dip at the texels)
static const float kGiBlurSigma = 3.0;  // the neighbours' blur: how many of the means' noise a neighbour may differ by and count in full
static const float kGiBlurFloor = 0.05; // ... and at least this share of the bounce (an entry whose rays all agree keeps no spread)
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
    // Its check last: a frame's blend may be asking for it meanwhile (a job on the compute queue).
    for (uint i = kGiWords; i > 0u; --i) gi[a + i - 1u] = 0u;
    return;
  }
  InterlockedAdd(gi[8], 1u);
  const uint w4 = gi[a + 4u];
  const uint level = (w4 >> 19) & 3u;
  InterlockedAdd(gi[1u + min(level, 2u)], 1u);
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
  if (level == 0u && fieldIsLeaf(int3(floor(fieldLocal(giCellLow(cell) + 0.5 * giCellMetres()))))) slices *= kGiLeafSlices;
  if (count == 0u || (s + params.frame) % slices == 0u) {
    // Settled (kGiLightAfter updates kept) and an update's spread under kGiLightNoise of its mean
    // (or dark): 4 rays (GIBS's rays where the noise is), from the list's end; else 16.
    const float m = dot(giBounceRaw(a), float3(0.2126, 0.7152, 0.0722)), m2 = asfloat(gi[a + 10u]);
    const bool light = count >= kGiLightAfter && sqrt(max(m2 - m * m, 0.0)) <= kGiLightNoise * m + 1e-4;
    uint at;
    InterlockedAdd(gi[light ? 28 : 0], 1u, at);
    gi[kGiHeader + (light ? params.giMask - at : at)] = s;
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
    gi[9] = gi[0] + gi[28];
    gi[29] = (gi[28] + 15u) / 16u;  // the 4-ray entries, 16 a group (updateLightMain)
    gi[30] = 1u;
    gi[31] = 1u;
    gi[11] = params.giMask;
    gi[20] = gi[17];  // the cascades: level 2's, a group a probe (a quarter of its 16 x 16 directions an update, cas2Main) ...
    gi[21] = 1u;
    gi[22] = 1u;
    gi[24] = gi[16];  // ... level 1's, a group a probe (cas1Main)
    gi[25] = 1u;
    gi[26] = 1u;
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

// The texel cache's slot for the face a ray hit at p (metres; face code f,
// normal n): opaque terrain's block at texel_quality's least level (medium and
// low key it so: terrain.slang terrainKeyLevel; far blocks a level or more up
// aren't found), else its texel (high's; a cut-out's), else a model's (f + 8)
// when models; kGiNone if none holds it.
uint hitTexel(float3 p, float3 n, uint f, bool models = true) {
  const float3 onAxis = step(0.99, abs(n));
  const float3 onPlane = round(p / kTexelMetres) * kTexelMetres;
  const uint least = keyLevelMin();
  if (least > 0u) {
    const float side = kTexelMetres * float(keySide(least));
    const uint t = giFindTexel(texelKey(lerp((floor((p - n * (kTexelMetres * 0.01)) / side) + 0.5) * side, onPlane, onAxis),
                                        f | (least << 5)));
    if (t != kGiNone) return t;
  }
  const float3 c = lerp((floor((p - n * (kTexelMetres * 0.01)) / kTexelMetres) + 0.5) * kTexelMetres, onPlane, onAxis);
  const uint t = giFindTexel(texelKey(c, f));
  return t != kGiNone || !models ? t : giFindTexel(texelKey(c, f + 8u));
}

// The light leaving the face a ray hit at p (metres; face code f, normal n):
// the texel cache's texel there (terrain's, else a model's; not with
// texelFirst false), else the face's entry at the level its distance gives,
// at least `least` (fixed: that level alone; leaves' entries are level 0's),
// asked for when ask. false: nothing known yet.
bool giHitLight(float3 p, float3 n, uint f, bool ask, out float3 L, uint least = 0u, bool fixed = false, bool texelFirst = true) {
  L = float3(0.0, 0.0, 0.0);
  if (texelFirst) {
  const uint t = hitTexel(p, n, f);
  if (t != kGiNone) {
    L = rgbValue(table[texelRemap(params.data / 4u * 20u + t, TEXEL_SLOTS)]);
    return true;
  }
  }
  const float3 pb = p - n * (giCellMetres() * 0.25);
  const uint level = fixed ? least : max(least, giLevelOf(pb));
  const int3 cell = giPatchOf(pb, f, level);
  const uint s = ask ? giAsk(cell, f, 2u, level) : giFind(cell, f, level);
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

// --- Cascades (Sannikov's radiance cascades, on the surface cache's levels) ---
//
// With gi_cascades (giFlags 8), an entry's own rays march only its interval,
// [0, giIntervalEnd(level)) (2 m from level 0, 6 m from level 1, x3 as the
// patches are; level 2's to kGiReach), and what's past it comes from the
// next level's cascade probes: a probe stands for a patch of a face at levels
// 1 and 2 (keyed as the entries are, its own tables after the cards) and
// keeps the light coming in from each of kCasSide x kCasSide directions over
// its hemisphere (8 x 8 at level 1, 16 x 16 at 2; the cells of the entries'
// cosine-weighted 4 x 4 grid split 2 x 2 and 4 x 4: the penumbra hypothesis,
// angle finer as the reach grows, place coarser), each from its own interval
// onward: level 1's rays to 6 m and then level 2's, level 2's to the end.
// A ray that gets to its interval's end with nothing hit takes the next
// level's light along its way: the four probes round its entry on the face's
// plane, bilinear, each the mean of its directions inside the ray's cell
// (casMerged). The far light comes in already averaged over many rays and
// updates, so an entry's bounce is mostly its near field's noise. An entry
// whose probes aren't lit yet marches the whole way, as without cascades.
// A probe's ray starts at its interval's start from a spot of its patch; one
// starting in something solid is left unknown (bit 16 of the sky's word),
// and the merge passes unknown directions over. The sun and the lights stay
// each entry's own.
// A probe: [0] its check, [1] the frame an entry last asked, [2] its cell's x,
// z (+ 32768), [3] its y (+ 32768), the face (3 bits from 16), the level (2
// from 19), its updates (8 from 24); then two words a direction (u the inner
// index, as the rays'): the light (R11G11B10, through the leaves and glass on
// the way) and the sky's share it sees (half).
static const uint kCasSide1 = 8u, kCasSide2 = 16u;
static const uint kCasHead = 4u;
static const uint kCasHistory = 16u;  // updates a direction's light is kept over
static const uint kCasCut = 2u;       // ... when the field changes
uint casSide(uint level) { return level == 1u ? kCasSide1 : kCasSide2; }
uint casSlots(uint level) { return (params.giMask + 1u) / (level == 1u ? 8u : 32u); }
uint casWords(uint level) { return kCasHead + 2u * casSide(level) * casSide(level); }
uint casBase(uint level) {
  const uint b1 = giCardAt(kGiCards);
  return level == 1u ? b1 : b1 + casSlots(1u) * casWords(1u);
}
uint casAt(uint level, uint s) { return casBase(level) + s * casWords(level); }
uint casListAt(uint level) {
  const uint e = casBase(2u) + casSlots(2u) * casWords(2u);
  return level == 1u ? e : e + casSlots(1u);
}
bool casOn() { return (params.giFlags & 8u) != 0u; }
// Where a level's own rays stop (metres): 4 Grid cells from level 0, x3 a level.
float giIntervalEnd(uint level) { return giCellMetres() * 4.0 * giLevelScale(level); }

// A probe's slot (its address), asked for this frame (put in if it isn't there), or kGiNone.
uint casAsk(uint level, int3 c, uint face) {
  const uint2 key = giKey(c, face, level);
  const uint mask = casSlots(level) - 1u;
  for (uint i = 0u; i < kGiProbes; ++i) {
    const uint a = casAt(level, (key.x + i) & mask);
    uint check = gi[a];
    if (check == 0u) {
      InterlockedCompareExchange(gi[a], 0u, key.y, check);
      if (check == 0u) {
        gi[a + 2u] = uint(c.x + 32768) | (uint(c.z + 32768) << 16);
        gi[a + 3u] = uint(c.y + 32768) | (face << 16) | (level << 19);
        check = key.y;
      }
    }
    if (check == key.y) {
      if (gi[a + 1u] != params.frame) gi[a + 1u] = params.frame;
      return a;
    }
  }
  InterlockedAdd(gi[27], 1u);
  return kGiNone;
}

// The four probes of level lc round p (metres, on the face's plane) between their middles, each
// asked for, w 0 where there's none or it isn't lit yet.
void casAround(float3 p, uint face, uint lc, out uint pa[4], out float pw[4]) {
  const uint axis = face >> 1;
  const uint ua = axis == 0u ? 1u : 0u, va = axis == 2u ? 1u : 2u;
  float3 n = float3(0.0, 0.0, 0.0);
  n[axis] = (face & 1u) != 0u ? -1.0 : 1.0;
  const int3 behind = giPatchOf(p - n * (giCellMetres() * 0.25), face, lc);
  const float3 q = (p + 0.5 * kBlockMetres) / giLevelMetres(lc) - 0.5;
  const float fu = q[ua] - floor(q[ua]), fv = q[va] - floor(q[va]);
  const int u0 = int(floor(q[ua])), v0 = int(floor(q[va]));
  for (uint k = 0u; k < 4u; ++k) {
    int3 cell = behind;
    cell[ua] = u0 + int(k & 1u);
    cell[va] = v0 + int(k >> 1);
    const uint a = casAsk(lc, cell, face);
    pa[k] = a == kGiNone ? 0u : a;
    pw[k] = a != kGiNone && (gi[a + 3u] >> 24) != 0u ? ((k & 1u) != 0u ? fu : 1.0 - fu) * ((k >> 1) != 0u ? fv : 1.0 - fv) : 0.0;
  }
}

// The light (rgb) and sky share (w) coming in at a ray's cell (ci, cj) of an m x m grid, from the
// level lc probes pa (weights pw): each the mean of its directions inside that cell, bilinear.
float4 casMerged(uint lc, uint pa[4], float pw[4], uint ci, uint cj, uint m) {
  const uint N = casSide(lc), span = N / m;
  float4 sum = float4(0.0, 0.0, 0.0, 0.0);
  float ws = 0.0;
  for (uint k = 0u; k < 4u; ++k) {
    if (pw[k] <= 0.0) continue;
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    uint known = 0u;
    for (uint b = 0u; b < span; ++b) {
      for (uint a = 0u; a < span; ++a) {
        const uint at = pa[k] + kCasHead + 2u * ((cj * span + b) * N + ci * span + a);
        const uint sw = gi[at + 1u];
        if ((sw >> 16) == 0u) continue;  // never traced
        acc += float4(rgbValue(gi[at]), halfValue(sw & 0xFFFFu));
        ++known;
      }
    }
    if (known == 0u) continue;
    sum += acc * (pw[k] / float(known));
    ws += pw[k];
  }
  return ws > 0.0 ? sum / ws : float4(0.0, 0.0, 0.0, 0.0);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void casPickMain(uint3 id: SV_DispatchThreadID) {
  const uint n1 = casSlots(1u);
  if (id.x >= n1 + casSlots(2u)) return;
  const uint level = id.x < n1 ? 1u : 2u, s = id.x < n1 ? id.x : id.x - n1;
  const uint a = casAt(level, s);
  if (gi[a] == 0u) return;
  if (params.frame - gi[a + 1u] > kGiKeep) {
    for (uint i = 0u; i < casWords(level); ++i) gi[a + i] = 0u;
    return;
  }
  InterlockedAdd(gi[level == 1u ? 18 : 19], 1u);
  uint count = gi[a + 3u] >> 24;
  if ((params.flags & 2u) != 0u && count > kCasCut) {  // the field changed: what it kept, soon replaced
    count = kCasCut;
    gi[a + 3u] = (gi[a + 3u] & 0xFFFFFFu) | (count << 24);
  }
  const uint slices = max((params.giFlags >> 8) & 0xFFu, 1u);
  if (count == 0u || (s + params.frame) % slices == 0u) {
    uint at;
    InterlockedAdd(gi[level == 1u ? 16 : 17], 1u, at);
    gi[casListAt(level) + at] = s;
  }
}

groupshared uint casNearA[4];
groupshared float casNearW[4];
// A thread a direction of a listed probe (a group a probe: level 1's 64 each
// update, level 2's a quarter of its 256 in turn): its ray over its interval
// (on into level 2's light at level 1), kept over kCasHistory updates.
void casUpdate(uint level, uint group, uint lane) {
  const uint N = casSide(level), quarters = N * N / 64u;
  const uint e = group;
  const bool live = e < gi[level == 1u ? 16 : 17];
  const uint a = live ? casAt(level, gi[casListAt(level) + e]) : 0u;
  const uint w2 = live ? gi[a + 2u] : 0u, w3 = live ? gi[a + 3u] : 0u;
  const int3 cell = int3(int(w2 & 0xFFFFu) - 32768, int(w3 & 0xFFFFu) - 32768, int(w2 >> 16) - 32768);
  const uint face = (w3 >> 16) & 7u, count = w3 >> 24;
  const uint k = (count % quarters) * 64u + lane;  // this update's direction
  const uint seen = count / quarters;              // the updates this direction has had
  const uint axis = face >> 1;
  const uint ua = axis == 0u ? 1u : 0u, va = axis == 2u ? 1u : 2u;
  float3 n = float3(0.0, 0.0, 0.0), tx = float3(0.0, 0.0, 0.0), ty = float3(0.0, 0.0, 0.0);
  n[axis] = (face & 1u) != 0u ? -1.0 : 1.0;
  tx[ua] = 1.0;
  ty[va] = 1.0;
  const float g = giCellMetres(), gl = giLevelMetres(level);
  const float3 low = giPatchLow(cell, face, level);
  float3 mid = low + 0.5 * gl;
  mid[axis] = low[axis] + 0.5 * g + n[axis] * 0.5 * g;
  if (lane == 0u) {
    uint pa[4];
    float pw[4];
    for (uint j = 0u; j < 4u; ++j) pa[j] = 0u, pw[j] = 0.0;
    if (live && level == 1u) casAround(mid, face, 2u, pa, pw);
    for (uint j = 0u; j < 4u; ++j) casNearA[j] = pa[j], casNearW[j] = pw[j];
  }
  GroupMemoryBarrierWithGroupSync();
  if (!live) return;
  // Its updates, whatever its rays find; past 127 back by 64, so the quarters keep turning.
  if (lane == 0u) gi[a + 3u] = (w3 & 0xFFFFFFu) | ((count + 1u >= 128u ? count - 63u : count + 1u) << 24);
  uint pa[4];
  float pw[4];
  for (uint j = 0u; j < 4u; ++j) pa[j] = casNearA[j], pw[j] = casNearW[j];
  const bool merge = level == 1u && pw[0] + pw[1] + pw[2] + pw[3] > 0.0;
  const float voxel = asfloat(fieldTiles[3]);
  const int3 tiles = fieldTileCount();
  const float3 D = float3(tiles * kFieldVoxels);
  const float3 origin = float3(asfloat(fieldTiles[0]), asfloat(fieldTiles[1]), asfloat(fieldTiles[2]));
  // Its way: its cell of the grid (u the inner index), turned a frame; from a spot of the patch, turned too.
  const uint shift = texelHash(uint3(gi[a], k, level), face, 0x5CA5u);
  const float2 turn = giR2(params.frame, shift), spot = giR2(params.frame + 0x5A5Au, shift ^ 0xC2B2AE35u);
  const uint ci = k % N, cj = k / N;
  const float u = (float(ci) + turn.x) / float(N), v = (float(cj) + turn.y) / float(N);
  const float r = sqrt(u), phi = 6.2831853 * v;
  const float3 d = tx * (r * cos(phi)) + ty * (r * sin(phi)) + n * sqrt(max(1.0 - u, 0.0));
  const float3 p = mid + tx * ((spot.x - 0.5) * gl * 0.9) + ty * ((spot.y - 0.5) * gl * 0.9);
  float3 o = fieldSunOrigin(p, n);
  if (any(o < 0.0) || any(o >= D)) return;
  const int lift = giSurface(o, n, tiles);
  if (lift == kGiNoSurface || lift == -(kFieldVoxels / kGridCells * 3) / 4) return;  // nothing of the patch's here: kept
  o += n * float(lift);
  // Its interval, marched from its start (Sannikov's: what's nearer is the finer level's to see;
  // marched from its own surface a probe a metre off met walls the finer ray had passed, and took
  // their light for the sky's past them). A start out of the field or in something solid: unknown.
  const float t0 = giIntervalEnd(level - 1u) / voxel;
  const float3 s = o + d * t0;
  if (any(s < 0.0) || any(s >= D) || fieldDistance(int3(floor(s)), tiles) <= 0.0) return;
  const float reach = (merge ? giIntervalEnd(level) : kGiReach) / voxel - t0;
  const FieldHit hit = fieldMarch(s, d, reach, (tiles.x + tiles.y + tiles.z) * kFieldVoxels, tiles, 0.0, true);
  if (hit.hit && hit.axis < 0) return;
  float3 L = float3(0.0, 0.0, 0.0);
  float sky = 0.0;
  float3 Lc;
  float tc;
  if (giCardHit(origin + s * voxel, d, (hit.hit ? hit.t : reach) * voxel, Lc, tc)) {
    L = Lc;
  } else if (hit.hit) {
    float3 hn = float3(0.0, 0.0, 0.0);
    hn[hit.axis] = d[hit.axis] > 0.0 ? -1.0 : 1.0;
    float3 Lh;
    if (!giHitLight(origin + (s + d * hit.t) * voxel, hn, uint(hit.axis) * 2u + (d[hit.axis] > 0.0 ? 1u : 0u), true, Lh, level)) return;
    L = Lh * hit.tint * hit.pass;
  } else {
    float exit = 1.0e30;
    [unroll] for (int ax = 0; ax < 3; ++ax) {
      if (d[ax] != 0.0) exit = min(exit, ((d[ax] > 0.0 ? D[ax] : 0.0) - s[ax]) / d[ax]);
    }
    if (exit <= reach || fieldAboveTops(s + d * reach)) {
      sky = fieldPassOf(hit);
    } else if (merge) {
      const float4 m = casMerged(2u, pa, pw, ci, cj, N);
      L = m.rgb * hit.tint * hit.pass;
      sky = m.w * fieldPassOf(hit);
    }
  }
  // What the leaves it went into stopped: the light leaving their face (as the entries' rays).
  if (hit.leafed && hit.leafAxis >= 0 && hit.pass < 1.0) {
    const int la = hit.leafAxis;
    float3 ln = float3(0.0, 0.0, 0.0);
    ln[la] = d[la] > 0.0 ? -1.0 : 1.0;
    float3 Ll;
    if (giHitLight(origin + (s + d * hit.leafT) * voxel, ln, uint(la) * 2u + (d[la] > 0.0 ? 1u : 0u), true, Ll, 0u, true)) L += Ll * (1.0 - hit.pass);
  }
  // Kept (bit 16 of the sky's word: known; a direction never traced isn't merged in as black).
  const uint at = a + kCasHead + 2u * k;
  const uint was = gi[at + 1u];
  const float w = seen == 0u || (was >> 16) == 0u ? 1.0 : 1.0 / float(min(seen + 1u, kCasHistory));
  const float3 Lnew = lerp(rgbValue(gi[at]), L, w);
  const float skyNew = lerp(halfValue(was & 0xFFFFu), sky, w);
  gi[at] = rgbBits(Lnew);
  gi[at + 1u] = halfBits(skyNew) | (1u << 16);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cas2Main(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID) { casUpdate(2u, gid.x, lid.x); }
[shader("compute")]
[numthreads(64, 1, 1)]
void cas1Main(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID) { casUpdate(1u, gid.x, lid.x); }

// A group's four entries' sums, a thread a ray (and the sun's rays and the
// lights spread over the first lanes): an entry's work in 16 short threads,
// not one long one (a few long ones would hold the frame up).
groupshared float4 giRayLight[64];  // a ray's bounce (rgb) and whether it counts (w)
groupshared float4 giRayMisc[64];   // its sky, its AO, whether it started inside; lanes 0-3: the cards on the quarter's sun (w)
groupshared float4 giRaySky[64];    // its sky's tint x it (rgb)
groupshared float3 giRayWay[64];    // its bounce's luminance along its way, over its cosine (the first moment's estimate)
groupshared float4 giRayAlbedo[64]; // a coarse patch's ray: the albedo it starts on (w 1 when it found a surface)
groupshared uint giCasA[64];        // each entry's next level's four cascade probes (casAround) ...
groupshared float giCasW[64];       // ... and their weights
groupshared float giLaneSmoke[64];  // the smoke on the sun, on the sky (giUpdate's smokeSunLane, smokeSkyLane)
groupshared float3 giLaneLamp[64];  // the lights this lane took (gLampFirst its index), summed by lane 0
groupshared float3 giCarried[16];   // an entry's carried light, fresh each update (its last lane's)
groupshared float4 giLaneSun[64];   // lanes 0-3: a quarter's sun (w) and tint x it (rgb)

// An entry's update, LANES threads (and rays) an entry: 16 (32 on Tier A: kGiRays; updateMain, the
// update list from the header's end) or 4 (updateLightMain, a settled entry's:
// the list from the end back; pickMain chooses). A 4-ray update keeps its
// history 4 times as long (kGiHistory x 16 / LANES), so the bounce is as smooth,
// and its spread and strays are taken as a 16-ray update's would be (its
// difference from the mean halved). 16 short threads an entry, not one long
// one (a few long ones would hold the frame up); 4-ray entries 16 to a wave,
// so a wave waits on 4 rays an entry, not 16.
void giUpdate<let LANES : uint>(uint3 id, uint3 lid) {
  const uint side = LANES >= 16u ? 4u : 2u, wide = LANES / side;  // the rays' grid over the hemisphere, wide x side (and the face's for their origins)
  const uint smokeSunLane = LANES >= 16u ? 5u : 1u, smokeSkyLane = LANES >= 16u ? 6u : 2u;
  const uint e = id.x / LANES, i = id.x % LANES, base = lid.x - i;
  const bool live = e < (LANES >= 16u ? gi[0] : gi[28]);
  const uint slot = live ? gi[kGiHeader + (LANES >= 16u ? e : params.giMask - e)] : 0u;
  const uint a = giAt(slot);
  const uint w3 = live ? gi[a + 3u] : 0u, w4 = live ? gi[a + 4u] : 0u;
  const int3 cell = int3(int(w3 & 0xFFFFu) - 32768, int(w4 & 0xFFFFu) - 32768, int(w3 >> 16) - 32768);
  const uint face = (w4 >> 16) & 7u, level = (w4 >> 19) & 3u;
  uint count = w4 >> 24;
  const uint axis = face >> 1;
  const uint ua = axis == 0u ? 1u : 0u, va = axis == 2u ? 1u : 2u;
  float3 n = float3(0.0, 0.0, 0.0);
  n[axis] = (face & 1u) != 0u ? -1.0 : 1.0;
  float3 tx = float3(0.0, 0.0, 0.0), ty = float3(0.0, 0.0, 0.0);
  tx[ua] = 1.0;
  ty[va] = 1.0;
  const float g = giCellMetres(), gl = giLevelMetres(level);  // the Grid's cell, the level's across the face
  float3 mid = giPatchLow(cell, face, level) + 0.5 * gl;
  mid[axis] = giPatchLow(cell, face, level)[axis] + 0.5 * g + n[axis] * 0.5 * g;
  const float voxel = asfloat(fieldTiles[3]);
  const int3 tiles = fieldTileCount();
  const float3 D = float3(tiles * kFieldVoxels);
  const float3 om = fieldSunOrigin(mid, n);
  const bool inField = all(om >= 0.0) && all(om < D);  // else nothing to march
  // A face of leaves (the cell behind it holds them): on its cell's face, not lifted.
  const bool leaf = live && inField && level == 0u && fieldIsLeaf(int3(floor(fieldLocal(mid - n * (g * 0.25)))));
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
  float4 rayAlbedo = float4(0.0, 0.0, 0.0, 0.0);  // a coarse patch's: what its ray starts on
  float3 lampPart = float3(0.0, 0.0, 0.0);
  const bool smoky = clouds.head.y > 0.5;
  float smokeLane = 1.0;  // the smoke on the sun (smokeSunLane), on the sky (smokeSkyLane)
  // The cascades: the next level's probes round its middle (its first lane asks for them); with
  // any lit, its rays stop at its interval's end and take theirs past it.
  const uint ent = lid.x / LANES;
  if (i == 0u) {
    uint qa[4];
    float qw[4];
    for (uint j = 0u; j < 4u; ++j) qa[j] = 0u, qw[j] = 0.0;
    if (live && inField && casOn() && level < 2u) casAround(mid, face, level + 1u, qa, qw);
    for (uint j = 0u; j < 4u; ++j) giCasA[ent * 4u + j] = qa[j], giCasW[ent * 4u + j] = qw[j];
  }
  GroupMemoryBarrierWithGroupSync();
  uint pa[4];
  float pw[4];
  for (uint j = 0u; j < 4u; ++j) pa[j] = giCasA[ent * 4u + j], pw[j] = giCasW[ent * 4u + j];
  const bool merge = pw[0] + pw[1] + pw[2] + pw[3] > 0.0;
  const float reachThis = merge ? giIntervalEnd(level) / voxel : reach;
  if (live && inField) {
    const bool ask = params.frame - gi[a + 1u] <= kGiKeep;  // a texel asked for it: its rays may ask for theirs
    const float3 origin = float3(asfloat(fieldTiles[0]), asfloat(fieldTiles[1]), asfloat(fieldTiles[2]));
    const uint shift = texelHash(uint3(gi[a], slot, 0u), face, 0x6B5EEDu);
    // The frame's turns of the two 4 x 4 grids, the hemisphere's and the face's.
    const float2 turn = giR2(params.frame, shift);
    const float2 spot = giR2(params.frame + 0x5A5Au, shift ^ 0xC2B2AE35u);
    // Ray i: its cell of the hemisphere's grid (cosine-weighted), from its own
    // cell of the face's (the cells paired by a fixed shuffle, 5 i + 3 mod 16).
    const float u = (float(i % wide) + turn.x) / float(wide), v = (float(i / wide) + turn.y) / float(side);
    const uint k = LANES >= 16u ? (i * 5u + 3u) & (LANES - 1u) : (i * 3u + 1u) & 3u;
    const float r = sqrt(u), phi = 6.2831853 * v;
    const float3 d = tx * (r * cos(phi)) + ty * (r * sin(phi)) + n * sqrt(max(1.0 - u, 0.0));
    rayWay = d / max(sqrt(max(1.0 - u, 0.0)), 0.2);  // over its cosine, the grazing ones capped (noise)
    const float3 p = mid + tx * (((float(k % wide) + spot.x) / float(wide) - 0.5) * gl * 0.9) +
                     ty * (((float(k / wide) + spot.y) / float(side) - 0.5) * gl * 0.9);
    float3 o = fieldSunOrigin(p, n);
    int lift = leaf ? 0 : giSurface(o, n, tiles);
    // A coarse patch's ray from where its plane has nothing solid behind (past a wall's end, over a
    // step down): no surface of the patch's there, and it counts for nothing.
    if (level > 0u && lift == -(kFieldVoxels / kGridCells * 3) / 4) lift = kGiNoSurface;
    o += n * float(lift == kGiNoSurface ? 0 : lift);
    if (level > 0u && lift != kGiNoSurface) rayAlbedo = float4(fieldAlbedo(int3(floor(o - n)), face), 1.0);
    if (all(o >= 0.0) && all(o < D)) {
      const FieldHit hit = fieldMarch(o, d, reachThis, steps, tiles, 0.0, true);  // a glass's solid texels are what it meets
      // A sprite's card before what it hit (or the reach): that instead.
      float3 Lc;
      float tc;
      const bool card = giCardHit(origin + o * voxel, d, (hit.hit ? hit.t : reachThis) * voxel, Lc, tc);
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
          if (giHitLight(origin + (o + d * hit.t) * voxel, hn, hf, ask, Lh, level)) {  // else nothing known there yet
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
          if (exit <= reachThis || fieldAboveTops(o + d * reachThis)) {
            rayMisc.x = fieldPassOf(hit);
            raySky.rgb = hit.tint * hit.pass;
          } else if (merge) {  // past its interval: the next level's light along its way
            const float4 m = casMerged(level + 1u, pa, pw, (i % wide) * side / wide, i / wide, side);
            rayLight.rgb = m.rgb * hit.tint * hit.pass;
            rayMisc.x = m.w * fieldPassOf(hit);
            raySky.rgb = hit.tint * hit.pass * m.w;
          }
        }
        // What the leaves it went into stopped: the light leaving their face.
        if (hit.leafed && hit.leafAxis >= 0 && hit.pass < 1.0 && rayLight.w > 0.0) {
          const int la = hit.leafAxis;
          float3 ln = float3(0.0, 0.0, 0.0);
          ln[la] = d[la] > 0.0 ? -1.0 : 1.0;
          float3 Ll;
          if (giHitLight(origin + (o + d * hit.leafT) * voxel, ln, uint(la) * 2u + (d[la] > 0.0 ? 1u : 0u), ask, Ll, 0u, true)) {
            rayLight.rgb += Ll * (1.0 - hit.pass);
          }
        }
      }
    }
    if (i < 4u && nl > 0.0 && L.y > 0.0 && params.sunLight > 0.0) {
      const float3 q = mid + tx * (((i & 1u) != 0u ? 0.25 : -0.25) * gl) + ty * (((i >> 1) != 0u ? 0.25 : -0.25) * gl);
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
      gLampStride = int(LANES);
      gLampSkip = carried;
      lampPart = fieldLampsAt(pm, n, anyCasters());
    }
    if (i == LANES - 1u) {
      float3 c = float3(0.0, 0.0, 0.0);
      if (carried >= 0) {
        gLampDisc = false;
        gLampFirst = carried;
        gLampStride = 1 << 20;
        gLampSkip = -1;
        c = fieldLampsAt(pm, n, anyCasters());
      }
      giCarried[ent] = c;
    }
    if (i == smokeSunLane && smoky && L.y > 0.0) smokeLane = smokeSun(pm + n * 0.01, L);
    if (i == smokeSkyLane && smoky) smokeLane = smokeSky(pm + n * 0.01, n, 8u, params.frame);
  }
  giRayLight[lid.x] = rayLight;
  giRayWay[lid.x] = rayWay * dot(rayLight.rgb, float3(0.2126, 0.7152, 0.0722));
  giRayAlbedo[lid.x] = rayAlbedo;
  giRayMisc[lid.x] = rayMisc;
  giRaySky[lid.x] = raySky;
  giLaneSun[lid.x] = lane;
  giLaneSmoke[lid.x] = smokeLane;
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
  for (uint j = 0u; j < LANES; ++j) {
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
  const float smokeS = giLaneSmoke[base + smokeSunLane], smokeK = giLaneSmoke[base + smokeSkyLane];
  if (valid <= 0.0) {
    // Buried: read by nobody, lit again in its slice. Else nothing it sees is
    // known yet (the entries it asked for are lit next frame): as it was.
    if (inside >= float(LANES)) {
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
  // A 4-ray update's difference from the mean, halved: its spread and strays as a 16-ray update's.
  const float m = giLuma(bounceWas), m2 = asfloat(gi[a + 10u]);
  const float y = m + (giLuma(bounceNow) - m) * sqrt(float(LANES) / float(kGiRays));
  uint strayed = 0u;  // 4 up, 8 down (word 9's bits 2 and 3)
  if (count > 0u) {
    const float dy = y - m;
    if (dy * dy > 4.0 * max(m2 - m * m, 0.0) + 0.01 * m * m + 1e-6) strayed = dy > 0.0 ? 4u : 8u;
    if (count > kGiCut && (strayed & w9) != 0u) count = kGiCut;
  }
  const uint was = count;
  count = min(count + 1u, kGiHistory * kGiRays / LANES);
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
    for (uint j = 0u; j < LANES; ++j) lamp += giLaneLamp[base + j];
    gi[a + 14u] = halfBits(lamp.r) | (halfBits(lamp.g) << 16);
    gi[a + 15u] = halfBits(lamp.b) | (lampGen << 16);
  } else {
    const uint w14 = gi[a + 14u];
    lamp = float3(halfValue(w14 & 0xFFFFu), halfValue(w14 >> 16), halfValue(w15 & 0xFFFFu));
  }
  lamp += giCarried[ent];
  // The bounce the texels read (word 16; gicommon.slang giBounceOf): with its 8 neighbours on its
  // plane at its level (a 1-2-1 tent), each as much as it agrees: in full within kGiBlurSigma of
  // the noise both means still carry (an update's spread over twice the updates kept), none far
  // past it (a sunlit patch's edge stays). Each entry's own rays left its mean a noise of its own,
  // and an open floor was blotched half a metre at a time.
  const float m2New = was == 0u ? y * y : lerp(m2, y * y, w);  // a 16-ray update's
  float3 blurred = bounceNew;
  {
    const float lc = giLuma(bounceNew);
    const float noise = sqrt(max(m2New - lc * lc, 0.0) * float(kGiRays / LANES) / (2.0 * float(count)));
    const float spread = kGiBlurSigma * 1.41421356 * noise + kGiBlurFloor * lc + 1e-4;
    float wsum = 1.0;
    for (int dv = -1; dv <= 1; ++dv) {
      for (int du = -1; du <= 1; ++du) {
        if (du == 0 && dv == 0) continue;
        int3 cn = cell;
        cn[ua] += du;
        cn[va] += dv;
        const uint sn = giFind(cn, face, level);
        if (sn == kGiNone) continue;
        const uint an = giAt(sn);
        if (!giLit(an)) continue;
        const float3 bn = giBounceRaw(an);
        const float dl = (giLuma(bn) - lc) / spread;
        const float wn = float((2 - abs(du)) * (2 - abs(dv))) * 0.25 * exp(-dl * dl) *
                         min(float(gi[an + 4u] >> 24) / float(kGiFadeIn), 1.0);
        blurred += bn * wn;
        wsum += wn;
      }
    }
    blurred /= wsum;
  }
  gi[a + 16u] = rgbBits(blurred);
  const float3 E = skyLight(params.sunLight * nl) * tint * (sunV * cardSun * smokeS) +
                   skyIrradiance(n) * (kGiAmbient * V * smokeK) * skyTint + lamp + blurred;
  // The albedo of what's just under the surface at the middle (a carpet's, not the floor's under it); leaves' their species'.
  const int at = leaf ? kGiNoSurface : giSurface(om, n, tiles);
  const int3 under = at == kGiNoSurface ? int3(floor(fieldLocal(mid - n * (g * 0.25)))) : int3(floor(om + n * (float(at) - 1.0)));
  float3 albedo = leaf ? fieldLeafAlbedo(under) : fieldAlbedo(under, face);
  if (level > 0u) {  // a coarse patch: the mean of what its rays started on (its middle may be a step or a gap)
    float4 as = float4(0.0, 0.0, 0.0, 0.0);
    for (uint j = 0u; j < LANES; ++j) as += giRayAlbedo[base + j];
    if (as.w > 0.0) albedo = as.rgb / as.w;
  }
  gi[a + 5u] = rgbBits(albedo / kGiPi * E);
  gi[a + 6u] = halfBits(bounceNew.r) | (halfBits(bounceNew.g) << 16);
  gi[a + 7u] = halfBits(bounceNew.b) | (halfBits(V) << 16);
  gi[a + 8u] = uint(round(saturate(sunV) * 65535.0)) | (uint(round(saturate(aoNew) * 65535.0)) << 16);
  gi[a + 10u] = asuint(m2New);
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

[shader("compute")]
[numthreads(64, 1, 1)]
void updateMain(uint3 id: SV_DispatchThreadID, uint3 lid: SV_GroupThreadID) { giUpdate<kGiRays>(id, lid); }
[shader("compute")]
[numthreads(64, 1, 1)]
void updateLightMain(uint3 id: SV_DispatchThreadID, uint3 lid: SV_GroupThreadID) { giUpdate<4>(id, lid); }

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
// Into the slot's lobe words: the blend puts it on the colour, times F and the
// ray's share (the rough band's rest is its ambient), not in the light leaving the texel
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
    const float3 cb = c - n * (giCellMetres() * 0.25);
    const uint level = giLevelOf(cb);
    const uint s = giAsk(giPatchOf(cb, faceCode(n), level), faceCode(n), 2u, level);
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
#ifndef TIER_A  // the RT cores march every light's (the set of the brightest changing as the torch moved popped)
    gLampMarchMost = true;
#endif
    E += fieldLampsAt(c, nS, anyCasters());
    gLampMarchMost = false;
  }
  return E;
}

// What a ray from o0 (local voxels) along r0 meets, lit (WebBXB's
// traceRecord): through the leaves and glass it crosses (stopping at a
// glass's solid texels), up to kReflectSurfaces surfaces (a smooth one
// reflects on), out of the field the sky's view. false: it started inside
// something solid. inGlass: o0 is in a pane it's leaving (glassMain), not one entered.
// gSeekGlass (glassMain's second pane): the first march stops at a pane it
// enters, gGlassMet, with where (local), its voxel and the axis it came in by.
static bool gSeekGlass = false, gGlassMet = false;
// A lobe's ray (reflectMain, reflect_rough): its footprint's width a metre out (2 alpha). Where
// its first hit's is wider than a Grid face, the hit takes GI's entry there, a face's light
// already that blurred (a texel's art under a wide lobe was noise to average out).
static float gReflectCone = 0.0;
// What it met, for the lobe's history (reflectResolveMain): how far it went first (metres), whether it (or what it
// reflected on to) was something that moves, whether it was a glass's solid texel.
static float gSeenFar = 0.0;
static bool gSeenMoves = false, gSeenGlass = false;
static float3 gGlassAt = float3(0.0, 0.0, 0.0);
static int3 gGlassVoxel = int3(0, 0, 0);
static int gGlassAxis = 0;
// trace_view: what a ray shows in place of its light, from the first thing it met: the texel's own
// colour, unlit; how far off it is (white at 16 m); the way its face looks (metres < 0: the sky).
float3 traceHitColour(float3 albedo, float metres, float3 n) {
  const uint view = traceView();
  if (metres < 0.0) return (view == 2u ? float3(0.3, 0.5, 1.0) : view == 3u ? float3(1.0, 0.0, 0.0) : float3(0.0, 0.0, 0.0)) * 0.3;
  return (view == 2u ? albedo : view == 3u ? float3(1.0, 1.0, 1.0) * saturate(metres / 16.0) : n * 0.5 + 0.5) * 0.3;
}
bool traceSeen(float3 o0, float3 r0, out float3 L, bool inGlass = false) {
  const int3 tiles = fieldTileCount();
  const float3 D = float3(tiles * kFieldVoxels);
  const bool giOn = (params.giFlags & 1u) != 0u;
  float3 r = r0, o = o0;
  L = float3(0.0, 0.0, 0.0);
  float3 thr = float3(1.0, 1.0, 1.0);
  gSeenFar = 0.0;
  gSeenMoves = false;
  gSeenGlass = false;
  for (uint b = 0u; b < kReflectSurfaces; ++b) {
    // As far as the field goes: a reach short of it ended rays bound for a tall
    // wall's upper part under its tops, and they took the ambient's floor (black).
    float exit = 1.0e30;
    [unroll] for (int a = 0; a < 3; ++a) {
      if (r[a] != 0.0) exit = min(exit, ((r[a] > 0.0 ? D[a] : 0.0) - o[a]) / r[a]);
    }
    gGlassEntryStops = gSeekGlass && b == 0u;
    const FieldHit h = fieldMarch(o, r, max(exit, 0.0), (tiles.x + tiles.y + tiles.z) * kFieldVoxels, tiles, 0.0, true,
                                  inGlass && b == 0u);
    gGlassEntryStops = false;
    // A rig nearer than what the field holds (they aren't in it): its texel as
    // lit this frame (rigHitLight), else lit here, else its albedo in the floor.
    if (cards[0].z > 0.5) {
      const float3 wo = fieldWorld(o);
      float tr;
      float3 ra;
      uint rr, rb, rf;
      if (rigHit(wo, r, (h.hit ? h.t : max(exit, 0.0)) * asfloat(fieldTiles[3]), tr, ra, rr, rb, rf)) {
        const float3 at = wo + r * tr;
        if (b == 0u) gSeenFar = tr;
        gSeenMoves = true;
        float3 Lr, ar, nr;
        const uint known = rigHitLight(at, rb, rf, Lr, ar, nr);
        if (traceHitView()) {
          L = traceHitColour(known == 0u ? ra : ar, tr, known == 0u ? -r : nr);
          break;
        }
        if (known == 1u) Lr = ar / kGiPi * reflectHitLight(at, nr, nr, 1.0);
        else if (known == 0u) Lr = ra * reflectFloor(-r);
        L += thr * Lr;
        break;
      }
    }
    if (h.glass) {
      gGlassMet = true;
      gGlassAt = o + r * h.t;
      gGlassVoxel = h.voxel;
      gGlassAxis = h.axis;
      return true;
    }
    if (!h.hit) {
      if (traceHitView()) {
        L = traceHitColour(L, -1.0, r);
        break;
      }
      L += thr * skyRadiance(r, false) * fieldThroughOf(h);  // out of the field
      if (b == 0u) gSeenFar = kLobeFarSky;
      break;
    }
    if (h.axis < 0) {
      if (b == 0u) return false;  // it started inside: nothing to say
      break;
    }
    float3 hn = float3(0.0, 0.0, 0.0);
    hn[h.axis] = r[h.axis] > 0.0 ? -1.0 : 1.0;
    const uint f = faceCode(hn);
    // The hit's texel centre (terrain.slang texelCentre: across the face, its middle; on the face's plane).
    const float3 ph = fieldWorld(o + r * h.t);
    if (b == 0u) {
      uint pane;
      gSeenFar = h.t * asfloat(fieldTiles[3]);
      gSeenGlass = fieldGlassyAt(h.voxel, pane);
    }
    const float3 axisM = step(0.99, abs(hn));
    const float3 hc = lerp((floor((ph - hn * (kTexelMetres * 0.01)) / kTexelMetres) + 0.5) * kTexelMetres,
                           round(ph / kTexelMetres) * kTexelMetres, axisM);
    const float3 through = fieldThroughOf(h);
    const float footprint = length(ph - fieldWorld(o0)) * gReflectCone;
    if (b == 0u && gReflectCone > 0.0 && giOn && footprint > giCellMetres()) {
      // The level as wide as the lobe's footprint there (or its distance's), the entry's light, not
      // the texel's: already that blurred.
      const uint least = !(asfloat(gi[7]) > 0.0) ? 0u : footprint > giLevelMetres(2u) ? 2u : footprint > giLevelMetres(1u) ? 1u : 0u;
      float3 Lh;
      if (giHitLight(ph, hn, f, giOn, Lh, least, false, false)) {
        L += thr * Lh * through;
        break;
      }
    }
    const HitSurface s = hitSurface(hc, hn, h.voxel);
    if (traceHitView()) {
      L = traceHitColour(s.known ? s.albedo : fieldAlbedo(h.voxel, f), h.t * asfloat(fieldTiles[3]), hn);
      break;
    }
    if (!s.known) {
      float3 Lh;
      if (!giHitLight(ph, hn, f, giOn, Lh)) Lh = fieldAlbedo(h.voxel, f) * reflectFloor(hn);
      L += thr * Lh * through;
      break;
    }
    const Pbr q = pbrAt(hn, s.T, s.B, s.nm, s.sm, s.albedo, -r);
    const float wq = pbrRayShare(q);
    float3 base;
    const uint t = wq > 0.0 ? kGiNone : s.model ? giFindTexel(texelKey(hc, f + 8u)) : hitTexel(ph, hn, f, false);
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
  return true;
}

// reflect_rough: a texel's lobe words (run 32, 4 a slot; texelslot.slang): [0] this frame's ray's
// light (R11G11B10), [1] its way (octahedral, 11 bits a side) and the frame (10 bits); [2] [3] the
// history (reflectResolveMain: RGB9E5; its spread, frames and the frame it was last taken). The camera
// of each of the last 1024 frames after the glass's list (reflectResolveMain: the view's turn since).
uint lobeWayBits(float3 d, uint frame) {
  d /= abs(d.x) + abs(d.y) + abs(d.z);
  const float2 o = d.z >= 0.0 ? d.xy : pbrOctWrap(d.xy);
  const uint2 q = uint2(round(saturate(o * 0.5 + 0.5) * 2047.0));
  return q.x | (q.y << 11) | ((frame & 1023u) << 22);
}
float3 lobeWayValue(uint w) {
  const float2 o = float2(float(w & 2047u), float((w >> 11) & 2047u)) / 2047.0 * 2.0 - 1.0;
  float3 d = float3(o, 1.0 - abs(o.x) - abs(o.y));
  if (d.z < 0.0) d.xy = pbrOctWrap(d.xy);
  return normalize(d);
}

#ifdef TIER_A
static const uint kLobeRays = 4u;  // a lobe's rays a frame (8: a third less shimmer standing, the worst view 15% slower)
#else
static const uint kLobeRays = 1u;
#endif
static const uint kLobeCutFrames = 2u;  // what a change in what they hit leaves of the history

#ifdef TIER_A
// Whether the last ray this texel fired (its way, how far it went: what its history holds) would
// meet something else now: an opaque-only query along it to a little past where it ended. Nearer
// (a door shut, Bob stepped in), or nothing where something was (a door opened): its history
// shows what isn't there. Its distance is a thousandth of 13 octaves' steps and its way 11 bits a
// side, so it's compared kLobeStaleSlack of the way loose. Not asked of a ray that met something
// that moves (the resolve sees to those) or a glass's solid texel (no opaque face there).
static const float kLobeStaleSlack = 0.04;
static const float kLobeStaleAlpha = 0.08;
bool lobeStale(uint slot, uint ra, float3 c, float3 n) {
  const uint met = table[texelLobeHitAt(slot, TEXEL_SLOTS)];
  const uint was = table[texelRemap(ra + 1u, TEXEL_SLOTS)] >> 22;
  if (fieldTiles[17] == 0u || (met & (1024u | (1u << 26))) != 0u || ((params.frame - was) & 1023u) > 8u) return false;
  const float3 l = lobeWayValue(table[texelRemap(ra + 1u, TEXEL_SLOTS)]);
  if (dot(l, n) < 0.05) return false;  // along the face: its way's rounding is the surface's
  const float voxel = asfloat(fieldTiles[3]);
  const float3 o = fieldSunOrigin(c, n), D = float3(fieldTileCount() * kFieldVoxels);
  float exit = 1.0e30;
  [unroll] for (int a = 0; a < 3; ++a) {
    if (l[a] != 0.0) exit = min(exit, ((l[a] > 0.0 ? D[a] : 0.0) - o[a]) / l[a]);
  }
  const float far = exp2(lobeFarValue(met)) / voxel, slack = far * kLobeStaleSlack + 2.0;
  const bool sky = far * voxel > 0.9 * kLobeFarSky;
  RayDesc ray;
  ray.Origin = o;
  ray.Direction = l;
  ray.TMin = 0.0;
  ray.TMax = max(min(sky ? exit : far + slack, exit), 0.0);
  RayQuery<RAY_FLAG_CULL_NON_OPAQUE> q;
  q.TraceRayInline(fieldScene, RAY_FLAG_CULL_NON_OPAQUE, 0xFF, ray);
  q.Proceed();
  const bool hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
  if (hit ? sky || q.CommittedRayT() < far - slack : !sky && far + slack < exit) return true;
  if (cards[0].z < 0.5) return false;
  float tr;
  float3 ra3;
  uint rr, rb, rf;
  return rigHit(fieldWorld(o), l, max((sky ? exit : far) - slack, 0.0) * voxel, tr, ra3, rr, rb, rf);
}
#endif

[shader("compute")]
[numthreads(64, 1, 1)]
void reflectMain(uint3 id: SV_DispatchThreadID) {
  const uint wa = reflectWorkAt();
  if (id.x >= list[wa]) return;
  const uint e = 8u + list[wa + 12u + id.x] * 5u;
  const uint slot = list[e];
  const uint sa = (params.mask + 1u) * 28u + slot * 4u;
  const uint sw = table[texelRemap(sa + 1u, TEXEL_SLOTS)];
  const bool lobe = (params.flags & 16384u) != 0u && !traceHitView();  // trace_view: the mirror's ray, one a texel
  const float3 c = float3(asfloat(list[e + 1u]), asfloat(list[e + 2u]), asfloat(list[e + 3u]));
  const uint w = list[e + 4u];
  const float3 n = normalize(float3(snormOf(w), snormOf(w >> 8), snormOf(w >> 16)));
  const Pbr p = pbrFromBits(table[texelRemap(sa, TEXEL_SLOTS)], sw, n, normalize(sky.camera.xyz - c));
  // One traceSeen for both ways (each call site inlines the whole trace; on Tier A two ran the
  // driver's compiler out of memory on a cold pipeline build): a mirror's ray, or kLobeRays of its
  // lobe's, each weighted as the lobe would send it and kept as one, their mean way standing for
  // them all where the neighbours take them (reflectResolveMain).
  const uint ra = (params.mask + 1u) * 32u + slot * 4u;
  const uint shift = table[texelRemap(slot * 4u, TEXEL_SLOTS)];
  const float a = max(pbrAlpha(p), kLobeMinAlpha);
#ifdef TIER_A
  if (lobe) {
    // Its history checked against the world (a query a texel): stale, cut as the resolve cuts it,
    // so this frame's rays take it over. A narrow lobe's only: a wide one's kept ray is its rays'
    // mean, which meets other things than they did with nothing changed.
    const uint h1 = table[texelRemap(ra + 3u, TEXEL_SLOTS)];
    if (a < kLobeStaleAlpha && ((h1 >> 16) & 63u) > kLobeCutFrames && lobeStale(slot, ra, c, n)) {
      table[texelRemap(ra + 3u, TEXEL_SLOTS)] = (h1 & ~(63u << 16)) | (kLobeCutFrames << 16);
    }
  }
#endif
  float3 sum = float3(0.0, 0.0, 0.0), way = float3(0.0, 0.0, 0.0);
  float wsum = 0.0, far = 0.0;
  bool moves = false, glass = false;
  gReflectCone = lobe ? 2.0 * a : 0.0;
  const uint rays = lobe ? kLobeRays : 1u;
  [loop] for (uint k = 0u; k < rays; ++k) {
    float3 l, L;
    float wk = 1.0;
    if (lobe) {
      // A ray from its lobe (R2 over the frames, turned by the texel's check hash), kept off the
      // face as pbrReflect's; its light and way for reflectResolveMain, which adds the reflection.
      const uint f = params.frame * kLobeRays + k;
      const float2 u = float2(float((f * 3242174889u + shift) >> 8), float((f * 2447445413u + shift * 0x9E3779B9u) >> 8)) / 16777216.0;
      l = pbrLobeSample(p.n, p.v, a, u);
      const float into = dot(l, n);
      if (into < 0.02) l = normalize(l + n * (0.02 - into));
      if (kLobeRays > 1u) wk = pbrLobeWeight(p.n, p.v, l, a) / max(pbrLobePdf(p.n, p.v, l, a), 1e-6);
    } else {
      l = pbrReflect(p, n);
    }
    if (!traceSeen(fieldSunOrigin(c, n), l, L) || !(wk > 0.0)) continue;
    sum += L * wk;
    way += l * wk;
    far += lobeFarOf(gSeenFar) * wk;
    wsum += wk;
    moves = moves || gSeenMoves;
    glass = glass || gSeenGlass;
  }
  gReflectCone = 0.0;
  const bool seen = wsum > 0.0;
  const float3 L = seen ? sum / wsum : float3(0.0, 0.0, 0.0);
  if (lobe) {
    table[texelRemap(ra, TEXEL_SLOTS)] = seen ? rgbBits(L) : 0u;
    table[texelRemap(ra + 1u, TEXEL_SLOTS)] = seen ? lobeWayBits(normalize(way), params.frame) : ((params.frame + 1u) & 1023u) << 22;  // not this frame's: passed over
    const uint ha = texelLobeHitAt(slot, TEXEL_SLOTS);
    table[ha] = (table[ha] & ~(2047u | (1u << 26))) | lobeFarBits(seen ? far / wsum : 0.0) | (moves ? 1024u : 0u) | (glass ? 1u << 26 : 0u);
    return;
  }
  // A mirror's: as it is, where the lobe's history goes (the blend adds it; no history is kept).
  table[texelRemap(ra + 2u, TEXEL_SLOTS)] = lobeKeptBits(L);
  table[texelRemap(ra + 3u, TEXEL_SLOTS)] = seen ? (1u << 16) | ((params.frame & 1023u) << 22) : 0u;
}

// reflect_rough: a thread a listed texel, after reflectMain. Its reflection from its own and its
// eight neighbours' rays on its plane (blendMain's, by their keys): the ratio estimator
// (Stachowiak 2015's ray reuse), each ray weighted by this texel's lobe there over the density it
// was drawn with at its own texel, so a bumped or rougher neighbour's ray counts as much as this
// lobe would have sent it. Then the history: kLobeMostFrames while the view stands still (the
// texel stays put, so only the view can make it stale), fewer as the view turned since it was
// last taken (NVIDIA ReBLUR's parallax: kept whole while the turn is small beside the lobe, none
// once it's the lobe's width; a steady pan keeps about lobe / turn a frame). A light lit or a door
// opened: kLobeStrayRun frames in a row whose rays' mean strays kLobeStray x the frames' kept spread the same way start
// it again from this frame's rays (GI's rule; one alone is noise; cut to a few frames, the old
// light faded out over a dozen). Capping it by the lobe and clipping it to
// a frame's nine rays' spread shimmered at a standstill: a frame was most of what showed. Once
// the history has kLobeFireflyFrames, each ray is held to kLobeFirefly x its light (a low sun's
// glow: the rays that met it were rare and many times the rest, and each one jolted the mean);
// a real change strays every ray, so the history starts again, unclamped.
// And what the rays hit (NVIDIA ReBLUR's hit distance): a frame whose rays went farther or less
// far than the history's did (past kLobeFarSigma of the frames' spread and kLobeFarFloor), or met
// Bob where it didn't, or the other way round, and whose light differs, shows something else: cut
// to kLobeCutFrames at once, its rays not clamped (a lit thing coming into it isn't a stray ray).
// While some of them meet something that moves, at most kLobeMovingFrames, so it leaves no trail.
#ifdef TIER_A
static const uint kLobeMostFrames = 16u;  // kLobeRays a frame: as steady over a quarter of the frames
#else
static const uint kLobeMostFrames = 63u;  // the history's 6 bits
#endif
static const float kLobeStray = 4.0;
static const float kLobeSeedSpread = 0.5;
static const uint kLobeStrayRun = 3u;  // frames in a row (two: a narrow lobe's neighbours' rays strayed by chance)
static const float kLobeStrayFloor = 0.25; // ... and at least this share of its light (rays that agree keep no spread: any change restarted it)
static const uint kLobeFireflyFrames = 4u;
static const float kLobeFirefly = 8.0;
static const float kLobeFarSigma = 3.0;
static const float kLobeFarFloor = 0.25;   // octaves: 19% farther
static const uint kLobeFarFrames = 8u;     // the rays' mean distance and its spread are over as many
// How far its light must differ too, of the frames' spread and of itself: with one ray a texel the
// edges of what moves flip by chance, and each cut shows as noise.
#ifdef TIER_A
static const float kLobeChangeSigma = 1.0, kLobeChangeFloor = 0.1;
static const float kLobeMovingFrames = 6.0;
#else
static const float kLobeChangeSigma = 2.5, kLobeChangeFloor = 0.25;
static const float kLobeMovingFrames = 16.0;
#endif
[shader("compute")]
[numthreads(64, 1, 1)]
void reflectResolveMain(uint3 id: SV_DispatchThreadID) {
  if (id.x == 0u) {  // this frame's camera, for the next frames' turn
    const uint r = lobeRingAt() + (params.frame & (kLobeRing - 1u)) * 4u;
    list[r] = asuint(sky.camera.x), list[r + 1u] = asuint(sky.camera.y), list[r + 2u] = asuint(sky.camera.z);
  }
  // The texels that fired, then those whose turn it wasn't (texelsun.slang pickMain).
  const uint wa = reflectWorkAt(), fired = list[wa];
  if (id.x >= fired + list[wa + 1u]) return;
  const uint e = 8u + (id.x < fired ? list[wa + 12u + id.x] : list[reflectWorkEnd() - (id.x - fired)]) * 5u;
  const uint slot = list[e];
  const uint sa = (params.mask + 1u) * 28u + slot * 4u;
  const uint sw = table[texelRemap(sa + 1u, TEXEL_SLOTS)];
  const float3 c = float3(asfloat(list[e + 1u]), asfloat(list[e + 2u]), asfloat(list[e + 3u]));
  const uint w = list[e + 4u];
  const uint face = (w >> 24) & 0x7Fu;
  const float3 n = normalize(float3(snormOf(w), snormOf(w >> 8), snormOf(w >> 16)));
  const float3 cam = sky.camera.xyz;
  const Pbr p = pbrFromBits(table[texelRemap(sa, TEXEL_SLOTS)], sw, n, normalize(cam - c));
  const float a = max(pbrAlpha(p), kLobeMinAlpha);
  const uint frame = params.frame & 1023u;
  // The history: [2] its light (RGB9E5), [3] the frames' means' variance (luma, a half; its low
  // 3 bits: how many frames in a row strayed, and whether up), its frames, the frame it was last taken.
  const uint ra = (params.mask + 1u) * 32u + slot * 4u;
  const uint h1 = table[texelRemap(ra + 3u, TEXEL_SLOTS)];
  float3 kept = lobeKeptValue(table[texelRemap(ra + 2u, TEXEL_SLOTS)]);
  float spread = halfValue(h1 & 0xFFF8u);
  uint frames = (h1 >> 16) & 63u, strayed = h1 & 7u;
  if (frames > 0u) {
    const uint r = lobeRingAt() + (h1 >> 22) * 4u;
    const float3 then = normalize(float3(asfloat(list[r]), asfloat(list[r + 1u]), asfloat(list[r + 2u])) - c);
    const float turn = acos(clamp(dot(then, p.v), -1.0, 1.0));
    frames = min(frames, uint(floor(float(kLobeMostFrames) * saturate(1.0 - turn / a))));
  }
  // The rays: this texel's (tent 4) and its neighbours' (tent 2 or 1) on its plane.
  float3 rays[9];
  float weights[9];
  uint rayCount = 0u;
  float3 sum = float3(0.0, 0.0, 0.0);
  float wsum = 0.0, ksum2 = 0.0, farSum = 0.0, farSum2 = 0.0, moves = 0.0;
  const bool axisFace = (face & 7u) < 6u;
  const float stride = kTexelMetres * float(keySide((face >> 5) & 3u));
  const uint axis = (face & 7u) >> 1;
  const float3 ta = axis == 0u ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
  const float3 tb = axis == 2u ? float3(0.0, 1.0, 0.0) : float3(0.0, 0.0, 1.0);
  for (int y = -1; y <= 1; ++y) {
    for (int x = -1; x <= 1; ++x) {
      const bool self = x == 0 && y == 0;
      if (!self && !axisFace) continue;  // a slope: its own rays
      const float3 cs = c + (ta * float(x) + tb * float(y)) * stride;
      const uint s = self ? slot : giFindTexel(texelKey(cs, face));
      if (s == kGiNone) continue;
      const uint rs = (params.mask + 1u) * 32u + s * 4u;
      const uint way = table[texelRemap(rs + 1u, TEXEL_SLOTS)];
      if ((way >> 22) != frame) continue;  // no ray of this frame's
      const float3 l = lobeWayValue(way);
      float pdf;
      if (self) {
        pdf = pbrLobePdf(p.n, p.v, l, a);
      } else {
        const uint ssa = (params.mask + 1u) * 28u + s * 4u;
        const uint ssw = table[texelRemap(ssa + 1u, TEXEL_SLOTS)];
        if (ssw == 0u) continue;
        const float sr = float((ssw >> 24) & 127u) / 127.0;
        pdf = pbrLobePdf(pbrNormalValue(table[texelRemap(ssa, TEXEL_SLOTS)]), normalize(cam - cs), l, max(sr * sr, kLobeMinAlpha));
      }
      const float k = float((2 - abs(x)) * (2 - abs(y))) * pbrLobeWeight(p.n, p.v, l, a) / max(pdf, 1e-6);
      if (!(k > 0.0)) continue;
      const float3 L = rgbValue(table[texelRemap(rs, TEXEL_SLOTS)]);
      const uint met = table[texelLobeHitAt(s, TEXEL_SLOTS)];
      const float far = lobeFarValue(met);
      rays[rayCount] = L;
      weights[rayCount] = k;
      ++rayCount;
      sum += L * k;
      farSum += far * k;
      farSum2 += far * far * k;
      moves += (met & 1024u) != 0u ? k : 0.0;
      wsum += k;
      ksum2 += k * k;
    }
  }
  const uint ha = texelLobeHitAt(slot, TEXEL_SLOTS);
  const uint met = table[ha];
  if (wsum > 0.0) {
    // What they hit against what the history's did.
    const float farNow = farSum / wsum, movesNow = moves / wsum;
    float far = lobeFarValue(met >> 11), farVar = float((met >> 21) & 31u) / 31.0 * 3.0, movesKept = float(met >> 27) / 31.0;
    farVar *= farVar;
    bool changed = false;
    if (frames > 0u) {
      const float df = farNow - far, dl = giLuma(sum) / wsum - giLuma(kept), lk = giLuma(kept);
      changed = (df * df > kLobeFarSigma * kLobeFarSigma * farVar + kLobeFarFloor * kLobeFarFloor || abs(movesNow - movesKept) > 0.5) &&
                dl * dl > kLobeChangeSigma * kLobeChangeSigma * spread + kLobeChangeFloor * kLobeChangeFloor * lk * lk;
      frames = min(frames, uint(lerp(float(kLobeMostFrames), kLobeMovingFrames, saturate(2.0 * max(movesNow, movesKept)))));
      if (changed) {
        frames = min(frames, kLobeCutFrames);
        strayed = 0u;
        far = farNow;
        movesKept = movesNow;
      } else {
        const float t = 1.0 / float(min(frames + 1u, kLobeFarFrames));
        farVar = lerp(farVar, df * df, t);
        far += df * t;
        movesKept += (movesNow - movesKept) * t;
      }
    } else {
      far = farNow;
      farVar = max((farSum2 / wsum - farNow * farNow) * ksum2 / (wsum * wsum), 0.01);
      movesKept = movesNow;
    }
    // (The share rounded toward this frame's, so it gets there.)
    const float share = movesKept * 31.0;
    table[ha] = (met & (2047u | (1u << 26))) | (lobeFarBits(far) << 11) | (uint(round(saturate(sqrt(farVar) / 3.0) * 31.0)) << 21) |
                (uint(clamp(movesNow > movesKept ? ceil(share) : floor(share), 0.0, 31.0)) << 27);
    const float cap = frames >= kLobeFireflyFrames && !changed ? kLobeFirefly * giLuma(kept) + 1e-4 : 1e30;
    sum = float3(0.0, 0.0, 0.0);
    float3 sum2 = float3(0.0, 0.0, 0.0);
    for (uint i = 0u; i < rayCount; ++i) {
      const float3 L = rays[i] * min(1.0, cap / max(giLuma(rays[i]), 1e-8));
      sum += L * weights[i];
      sum2 += L * L * weights[i];
    }
    const float3 mean = sum / wsum;
    bool fresh = frames == 0u;
    if (!fresh) {
      const float lk = giLuma(kept), dev = giLuma(mean) - lk;
      const bool strays = dev * dev > kLobeStray * kLobeStray * spread + kLobeStrayFloor * kLobeStrayFloor * lk * lk + 1e-6;
      // In a row the same way (bits 0-1 the count, bit 2 up): kLobeStrayRun of them, it changed.
      const uint up = dev > 0.0 ? 4u : 0u;
      strayed = !strays ? 0u : (strayed & 4u) == up && (strayed & 3u) != 0u ? strayed + 1u : up | 1u;
      fresh = (strayed & 3u) >= kLobeStrayRun;
      frames = min(frames + 1u, kLobeMostFrames);
      const float t = 1.0 / float(frames);
      spread = lerp(spread, dev * dev, t);
      kept = lerp(kept, mean, t);
    }
    if (fresh) {
      // A fresh history: the frames' spread from this frame's rays' (over their effective count),
      // at least kLobeSeedSpread of its light (one frame's rays often all agree: the next frame
      // that didn't strayed, and the history started again and again).
      const float3 sigma2 = max(sum2 / wsum - mean * mean, float3(0.0, 0.0, 0.0));
      const float lm = giLuma(mean);
      spread = max(giLuma(sigma2) * ksum2 / (wsum * wsum), kLobeSeedSpread * kLobeSeedSpread * lm * lm);
      strayed = 0u;
      kept = mean;
      frames = 1u;
    }
  } else if (frames == 0u) {
    return;  // nothing traced here yet
  }
  table[texelRemap(ra + 2u, TEXEL_SLOTS)] = lobeKeptBits(kept);
  table[texelRemap(ra + 3u, TEXEL_SLOTS)] = (halfBits(min(spread, 60000.0)) & 0xFFF8u) | strayed | (frames << 16) | (frame << 22);
}

// --- Glass (WebBXB gpu/glass.js): shaded, not blended ---
// A thread a glass texel the glass key pass listed (terrain.slang
// fsShadeGlass; the list after the work lists, params.giPad): from its
// centre, toward the camera, F of its reflection (the bumped normal's, traced
// as reflectMain's; over the rough band the rest the ambient at R) plus the
// rest of a ray through it: refracted in at the index its F0 gives (1.5 at
// 0.04), walked through the glass's Grid cells (fieldGlassWalk: out with the
// exit's Fresnel, back in past the critical angle, at most 4 times, or a
// solid texel on the far face, a frame, seen as its face is lit; trapped,
// the ambient), tinted by the texel's own image
// (the field's: its art's colour at its alpha's strength) over the blocks it
// went through (Beer-Lambert), then traced on as reflectMain's ray is (more
// glass on its way tints it, straight; a solid texel stops it). Every texel
// its own view through, as every texel its own light. Into the slot's lights'
// part (2 words, halves; a glass slot isn't listed, so they're spare) and the
// frame's tag in its glass tint word; terrain.slang fsBlend adds the
// highlights (glassLampMain's, the sun's) and draws it opaque. With
// glass_layers 2 (flag 512) a pane met on the way out is refracted into and
// walked too (WebBXB's GLASS_LAYERS: in by (1 - F), tinted by the texel it
// went in by; its reflection is lost, as WebBXB's); glass_dispersion (1024)
// walks red and blue at the index x (1 -/+ 0.02), each its own colour's.
static const float kGlassDispersion = 0.02;
static const float kGlassReflectTraceF = 0.1;  // texel_quality medium and low: glassMain traces its reflection from this F

// A frame met from inside a walk: its texel as its face is lit (the texel cache's light word, else lit here).
float3 glassFrameSeen(GlassWalk g) {
  const float3 hn = g.nOut;
  const float3 ph = fieldWorld(g.p);
  const float3 axisM = step(0.99, abs(hn));
  const float3 hc = lerp((floor(ph / kTexelMetres) + 0.5) * kTexelMetres, round(ph / kTexelMetres) * kTexelMetres, axisM);
  const int3 hv = int3(floor(g.p - g.nOut * 0.01));
  const uint t = hitTexel(ph, hn, faceCode(hn), false);
  if (t != kGiNone) return rgbValue(table[texelRemap(params.data / 4u * 20u + t, TEXEL_SLOTS)]);
  const HitSurface s = hitSurface(hc, hn, hv);
  return (s.known ? s.albedo : fieldAlbedo(hv, faceCode(hn))) / kGiPi * reflectHitLight(hc, hn, hn, 1.0);
}

// How a texel's ray through ended (glass_view path and thickness): kGlassOut,
// kGlassFrame, kGlassTrapped, or 3 no glass behind it; the panes it went
// through, whether it reflected inside, the voxels it walked in glass.
static uint gGlassEnd = 3u, gGlassPanes = 0u;
static bool gGlassBounced = false;
static float gGlassLen = 0.0;

// What shows through the glass texel at o (local voxels; face n, bumped nS,
// F its reflection's) toward V, at index ior: refracted in, walked, out and
// traced on (or into a second pane, layers); times what got through.
float3 glassThrough(float3 o, float3 n, float3 nS, float3 V, float3 F, float ior, float f0, float skyFloor, bool layers) {
  gGlassEnd = 3u, gGlassPanes = 0u, gGlassBounced = false, gGlassLen = 0.0;
  float3 d = refract(-V, nS, 1.0 / ior);
  if (dot(d, d) < 1e-8) d = -n;
  const float into = dot(d, n);
  if (into > -0.02) d = normalize(d - n * (0.02 + into));  // a bump can't turn it back out
  float3 through = float3(1.0, 1.0, 1.0) - F;
  const int3 v = int3(floor(o - n * 0.01));
  uint word;
  // No glass behind the face: traced straight on from half a voxel in.
  const bool glassy = fieldGlassyAt(v, word);
  float3 tint = float3(0.0, 0.0, 0.0);
  float3 p = o - n * 0.5;
  bool solid;
  if (glassy) {
    int a = 0;
    if (abs(n.y) > abs(n[a])) a = 1;
    if (abs(n.z) > abs(n[a])) a = 2;
    // Its texel's tint (the field's image of this face, as a ray coming in reads it).
    tint = fieldPaneEntered(word, v, o, -n, 0.0, a, solid).xyz;
    p = o - n * 0.01;
  }
  // One traceSeen in the loop: each call site inlines the whole trace, and on
  // Tier A (ray queries) glassMain's seven lost the device.
  [loop] for (uint layer = 0u; layer < 2u; ++layer) {
    float3 from = p, way = d;
    if (glassy) {
      const GlassWalk g = fieldGlassWalk(p, d, ior, f0);
      through *= exp(tint * (g.len / float(kFieldVoxels))) * g.pass;
      gGlassEnd = g.end, gGlassPanes += 1u, gGlassBounced = gGlassBounced || g.bounces > 0, gGlassLen += g.len;
      if (g.end == kGlassFrame) return through * glassFrameSeen(g);
      if (g.end != kGlassOut) return through * skyIrradiance(g.d) * (kGiAmbient * skyFloor / kGiPi);  // trapped
      from = g.p - g.nOut * 0.01;
      way = g.d;
    }
    float3 L;
    gSeekGlass = glassy && layers && layer == 0u;
    const bool seen = traceSeen(from, way, L, glassy);
    gSeekGlass = false;
    if (!gGlassMet) return seen ? through * L : float3(0.0, 0.0, 0.0);
    // The next pane: in by (1 - F) at its flat face, tinted by the texel it went in by.
    gGlassMet = false;
    float3 nf = float3(0.0, 0.0, 0.0);
    nf[gGlassAxis] = way[gGlassAxis] > 0.0 ? -1.0 : 1.0;
    uint w2;
    fieldGlassyAt(gGlassVoxel, w2);
    tint = fieldPaneEntered(w2, gGlassVoxel, gGlassAt, way, 0.0, gGlassAxis, solid).xyz;
    through *= 1.0 - (f0 + (1.0 - f0) * pow(1.0 - abs(way[gGlassAxis]), 5.0));
    d = refract(way, nf, 1.0 / ior);
    if (dot(d, d) < 1e-8) d = way;
    p = gGlassAt - nf * 0.01;
  }
  return float3(0.0, 0.0, 0.0);
}
// Two lanes a glass texel (TerrainPass: twice the list's threads): the even
// its reflection, the odd its view through, added after the group's barrier.
// One lane walking both took the two chains' time end to end. Tier A: the even
// lane walks both, no barrier (ray queries before a group barrier lost the
// device on the 5060 Ti, driver 621.40; the split moved the frame nothing).
groupshared float3 gGlassLane[64];
[shader("compute")]
[numthreads(64, 1, 1)]
void glassMain(uint3 id: SV_DispatchThreadID, uint3 lid: SV_GroupThreadID) {
  const uint at = params.giPad;
  const uint item = id.x >> 1u;
  const bool reflectLane = (id.x & 1u) == 0u;
#ifdef TIER_A
  const bool throughLane = reflectLane;
#else
  const bool throughLane = !reflectLane;
#endif
  // A debug view in the blend: the forward draw shows it.
  const uint view = (params.flags >> 6) & 3u;
  bool active = item < min(list[at], kGlassListMost) &&
                (params.flags & (28u | 256u)) == 0u && (params.giFlags & 6u) == 0u && view == 0u;
  const uint e = at + 8u + item * 5u;
  const uint slot = active ? list[e] : 0u;
  const uint sa = (params.mask + 1u) * 28u + slot * 4u;
  const uint sw = active ? table[texelRemap(sa + 1u, TEXEL_SLOTS)] : 0u;
  active = active && sw != 0u;  // no PBR here: the forward draw
  // texel_quality medium and low (kTexelQuality): traced in its turn of every 2 or 3 frames;
  // fsBlend takes a trace that many frames old (the tag's age).
  if (active && kTexelQuality > 1) {
    const uint tag = table[texelRemap(params.data / 4u * 16u + slot, TEXEL_SLOTS)];
    if (tag != 0u && (((params.drawn & 511u) + 1u - tag) & 511u) < kGlassKept && !qualityTurn(slot + params.frame))
      active = false;
  }
  const uint glassView = (params.flags >> 11) & 7u;
  float3 value = float3(0.0, 0.0, 0.0), throughValue = float3(0.0, 0.0, 0.0);
  if (active) {
    const float3 c = float3(asfloat(list[e + 1u]), asfloat(list[e + 2u]), asfloat(list[e + 3u]));
    const uint w = list[e + 4u];
    const float3 n = normalize(float3(snormOf(w), snormOf(w >> 8), snormOf(w >> 16)));
    const float3 V = normalize(sky.camera.xyz - c);
    const Pbr p = pbrFromBits(table[texelRemap(sa, TEXEL_SLOTS)], sw, n, V);
    const bool giOn = (params.giFlags & 1u) != 0u;
    const float skyFloor = giOn ? params.giFloor : params.sun.w;
    if (reflectLane) {
      // Its reflection.
      const float3 r = pbrReflect(p, n);
      // texel_quality medium and low: where F is small (a pane seen straight on: 4%) its
      // reflection is the ambient at R, not a march.
      const float share = kTexelQuality > 1 && !traceHitView() && max(p.F.r, max(p.F.g, p.F.b)) < kGlassReflectTraceF ? 0.0 : pbrRayShare(p);
      float3 refl = float3(0.0, 0.0, 0.0);
      if (share > 0.0) {
        float3 L;
        if (traceSeen(fieldSunOrigin(c, n), r, L)) refl = L * share;
      }
      if (share < 1.0) refl += skyIrradiance(r) * ((1.0 - share) * lerp(skyFloor, 1.0, fieldSkySeen(c, n, 4u, kGiReach)) / kGiPi);
      value = p.F * refl;
      if (traceHitView()) value = share > 0.0 ? refl / share : kTraceViewNone;
      if (traceView() == 1u) value = traceTexelColour(table[texelRemap(slot * 4u, TEXEL_SLOTS)]);
    }
    if (throughLane) {
      // Through it: in at the index its F0 gives (1.5 at 0.04).
      const float f0 = p.f0.g;
      const float s0 = sqrt(clamp(f0, 0.0, 0.81));
      const float ior = (1.0 + s0) / (1.0 - s0);
      const float3 o = fieldLocal(c);
      const bool layers = (params.flags & 512u) != 0u;
      // glass_dispersion: red, green and blue walked apart (one call site, as glassThrough's trace).
      const uint walks = (params.flags & 1024u) != 0u ? 3u : 1u;
      float3 through = float3(0.0, 0.0, 0.0);
      [loop] for (uint c = 0u; c < walks; ++c) {
        const float k = walks == 1u ? 1.0 : 1.0 + kGlassDispersion * (float(c) - 1.0);
        const float3 t = glassThrough(o, n, p.n, V, p.F, ior * k, f0, skyFloor, layers);
        if (walks == 1u) through = t;
        else through[c] = t[c];
      }
      throughValue = through;
      // glass_view (tone mapped mid grey at 0.3, as the other views): how the ray through ended (red a frame from
      // inside, green out, blue out after reflecting inside, cyan through two panes, white trapped, grey no glass
      // behind the face); the metres walked in glass (white at two blocks).
      if (glassView == 1u) {
        throughValue = gGlassEnd == kGlassFrame ? float3(1.0, 0.2, 0.2)
              : gGlassEnd == kGlassOut ? (gGlassPanes > 1u ? float3(0.2, 1.0, 1.0) : gGlassBounced ? float3(0.2, 0.4, 1.0) : float3(0.2, 1.0, 0.2))
              : gGlassEnd == kGlassTrapped ? float3(1.0, 1.0, 1.0) : float3(0.5, 0.5, 0.5);
        throughValue *= 0.3;
      } else if (glassView == 2u) {
        throughValue = float3(1.0, 1.0, 1.0) * (0.3 * saturate(gGlassLen / float(2 * kFieldVoxels)));
      }
    }
  }
#ifndef TIER_A
  gGlassLane[lid.x] = reflectLane ? value : throughValue;
  GroupMemoryBarrierWithGroupSync();
#endif
  if (!active || !reflectLane) return;
  // Its view: the reflection plus what comes through (glass_view: through alone (3, and the path's
  // views 1 and 2, which the odd lane wrote in its place), or the reflection alone (4)).
#ifdef TIER_A
  const float3 through = throughValue;
#else
  const float3 through = gGlassLane[lid.x + 1u];
#endif
  const float3 colour = glassView >= 1u && glassView <= 3u ? through : glassView == 4u ? value : value + through;
  const uint q = params.data / 4u * 17u + slot * 2u;
  table[texelRemap(q, TEXEL_SLOTS)] = halfBits(colour.r) | (halfBits(colour.g) << 16);
  table[texelRemap(q + 1u, TEXEL_SLOTS)] = halfBits(colour.b);
  table[texelRemap(params.data / 4u * 16u + slot, TEXEL_SLOTS)] = (params.drawn & 511u) + 1u;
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
  // The sun's terms in this texel's slice of the list's (render/mirror_light.cpp: 1 all of them, the list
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

// --- Tier A: the sun off the mirrors, traced (texellamp.slang lampMain reads it) ---
//
// Where the gather (mirrorcommon.slang mirrorLightAt) asks, from each receiver, which mirror the sun
// is seen in, this sends the light the other way: kMirrorSplatRays rays a mirror texel a frame, each
// along the sun reflected off that texel's own bumped normal (its cache words: Fresnel x smoothness x
// its shadow, and its lobe), spread over the lobe (its roughness, at least the sun's disc), on the RT
// cores to the first face (glass tints it, leaves let some by; a rig in the way stops it), whose
// texel cache slot it adds its light to (texelslot.slang texelMirrorAt). So a bump that turns the
// light sends it elsewhere and the light gathers where bumps focus it, as the gather can't. The
// light a ray carries: the sun's on the mirror texel's area (its cosine) over the ray count, spread
// on the receiving texel's (or key block's) area. The lights' mirror light stays gathered.
#ifdef TIER_A
static const uint kMirrorSplatRays = 4u;
uint mirrorSplatHash(uint x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}
#endif
[shader("compute")]
[numthreads(64, 1, 1)]
void mirrorSplatMain(uint3 id: SV_DispatchThreadID) {
#ifdef TIER_A
  const uint texel = id.x / kMirrorSplatRays, k = id.x % kMirrorSplatRays;
  if (texel >= uint(mirrors[0].y) || params.sunLight <= 0.0 || fieldTiles[17] == 0u) return;
  const uint count = uint(mirrors[0].x);
  uint r = 0u;
  for (uint q = 1u; q < count; ++q) {
    if (uint(mirrors[kMirrorHeader + 4u * q + 2u].w) <= texel) r = q;
  }
  const MirrorRect m = mirrorRect(r);
  if ((m.mask & kMirrorSunBit) == 0u) return;
  const float3 send = rgbValue(mirrorCache[texel * kMirrorWords]);
  if (!any(send > 1e-4)) return;
  const uint lobe = mirrorCache[texel * kMirrorWords + 1u];
  const float3 L = params.sun.xyz;
  const float cosM = dot(L, m.n);
  if (cosM <= 0.0) return;
  // Its rays over the frames: a low-discrepancy run (Roberts' R4), the same at every mirror texel, so a
  // flat mirror's rays land on an even lattice each frame and every receiver takes about as many
  // (a run of its own each, or random spots, left each receiver a count that flickered).
  const float4 shift = float4(0.5, 0.5, 0.5, 0.5);
  const float i = float((params.frame * kMirrorSplatRays + k) & 0xFFFFFu);
  const float4 u = frac(shift + i * float4(0.85667488, 0.73389185, 0.62870672, 0.53859725)) * 0.998 + 0.001;
  // From a spot in the texel, along its way (its bumped normal's reflection) spread over the sun's disc:
  // its roughness dims what it sends (the cache's smoothness share), as the gather's does, but doesn't
  // spread it (a lobe as wide as these faces' roughness smeared the window's frames off them).
  const uint local = texel - m.base;
  const uint iv = local / m.nu, iu = local - iv * m.nu;
  float3 h;
  h[m.axis] = m.plane;
  h[m.ua] = m.uv.x + (float(iu) + u.x) * kTexelMetres;
  h[m.va] = m.uv.y + (float(iv) + u.y) * kTexelMetres;
  const float3 way = mirrorLobeWay(lobe);
  const float3 t1 = normalize(cross(way, abs(way.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
  const float3 t2 = cross(way, t1);
  const float rho = asfloat(fieldTiles[9]) * sqrt(u.z), phi = u.w * 6.2831853;
  const float3 d = normalize(way + (t1 * cos(phi) + t2 * sin(phi)) * rho);
  if (dot(d, m.n) <= 0.02) return;
  const int3 tiles = fieldTileCount();
  const float voxel = asfloat(fieldTiles[3]);
  const float3 o = fieldSunOrigin(h, m.n);
  const FieldHit fh = fieldMarch(o, d, kMirrorReach / voxel, (tiles.x + tiles.y + tiles.z) * kFieldVoxels, tiles, 0.0, false, false, true);
  if (!fh.hit || fh.axis < 0) return;
  const float3 ph = fieldWorld(o + d * fh.t);
  if (cards[0].z > 0.5) {
    float tr;
    float3 ra;
    uint rr, rb, rf;
    if (rigHit(fieldWorld(o), d, fh.t * voxel, tr, ra, rr, rb, rf)) return;  // Bob in the way
  }
  float3 hn = float3(0.0, 0.0, 0.0);
  hn[fh.axis] = d[fh.axis] > 0.0 ? -1.0 : 1.0;
  const uint f = faceCode(hn);
  // Shared with the four texels (or the key blocks, medium and low) round where it landed, bilinear,
  // each as hitTexel finds it; what lands on none goes to those that hold it (one slot each, the
  // count of rays a receiver took flickered from frame to frame).
  const uint least = keyLevelMin();
  const float side = float(keySide(least)), s = kTexelMetres * side;
  const uint ua = fh.axis == 0 ? 1u : 0u, va = fh.axis == 2 ? 1u : 2u;
  const float3 inside = ph - hn * (kTexelMetres * 0.01);
  const float2 g = float2(inside[ua], inside[va]) / s - 0.5;
  const float2 g0 = floor(g), fr = g - g0;
  uint slots4[4];
  float w4[4], wsum = 0.0;
  [unroll] for (uint q = 0u; q < 4u; ++q) {
    const float2 cell = g0 + float2(float(q & 1u), float(q >> 1));
    float3 c = ph;
    c[ua] = (cell.x + 0.5) * s;
    c[va] = (cell.y + 0.5) * s;
    c[fh.axis] = round(ph[fh.axis] / kTexelMetres) * kTexelMetres;
    uint t = least > 0u ? giFindTexel(texelKey(c, f | (least << 5))) : kGiNone;
    if (t == kGiNone && least == 0u) {
      t = giFindTexel(texelKey(c, f));
      if (t == kGiNone) t = giFindTexel(texelKey(c, f + 8u));
    }
    slots4[q] = t;
    w4[q] = t == kGiNone ? 0.0 : ((q & 1u) != 0u ? fr.x : 1.0 - fr.x) * ((q >> 1) != 0u ? fr.y : 1.0 - fr.y);
    wsum += w4[q];
  }
  if (!(wsum > 1e-4)) return;
  const float3 e = skyLight(params.sunLight) * send * (cosM / (float(kMirrorSplatRays) * side * side * wsum)) * fh.tint * fh.pass * saturate(fh.vis);
  [unroll] for (uint q = 0u; q < 4u; ++q) {
    if (w4[q] <= 0.0) continue;
    const uint a = texelMirrorAt(slots4[q], params.mask + 1u, kTexelQuality > 1);
    [unroll] for (uint c = 0u; c < 3u; ++c) {
      const uint add = uint(min(e[c] * w4[q] * kMirrorSplatScale, 1.0e6) + 0.5);
      if (add > 0u) InterlockedAdd(table[a + c], add);
    }
  }
#endif
}
