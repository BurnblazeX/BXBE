// --- The visible-texel table's sun: the field marched once a listed texel (texelcache.slang) ---
//
// The shade pass shades a texel but for the field's shadow, and lists it
// (slot, centre, normal) when the sun reaches its face. Here a thread a
// listed texel marches the field (fieldcommon.slang fieldSun) - densely, not
// one lane in a dozen as a fragment would - into the slot's visibility,
// which the read multiplies the sun's share by.
//
// The sun store (WebBXB's sun store, split shading): a texel's shadow (the
// march, near and far; the cards stay live, in the read) and its glass's
// tint are kept across frames, made in the store's epoch, which moves on when
// anything they depend on changes: the field (an edit, its window moved, the
// sun's mode), the sun map redrawn (the sun turned 0.001 rad, Bob left its
// middle) or its softness. A stale texel is marched again in its slice of the
// frames (a frame in params.slices' low byte: cvar sun_slices); a texel
// without one at once (newly seen, or every texel on a restart: the sun
// jumped). Whichever the mode: the cone, the hard ray, or the kSunRays rays
// over the disc and the texel (mode 2), their mean kept.
//
// The glass's tint on the sun's way (fieldcommon.slang; nothing with no glass
// in the field): the hard ray's its own; else the mean over the kSunRays rays
// across the disc (and the texel) of each one's tint, as much as it gets
// through: the glass's shadow takes the sun's penumbra, as the solid's does.
// The rays' fire with theirs; the cone's when it's marched again where the
// texel's last tint wasn't white, its cone's own ray crosses glass, the field
// changed since, or it's new; else an eighth of them an epoch (the sun
// moving a penumbra on). Kept in the slot's tint word (from
// params.tintAt; the top bit, RGB8 as fieldTint8 keeps it: a caustic can
// focus it past 1), where the blend colours the sun's share with it.
//
// Then the blend (blendMain): each listed texel's shadow is the 1-2-1 tent
// over it and its 8 neighbours on its face (found by their keys), those that
// keep one: no steps between the rays' levels or the cone's. Times the cloud
// spells' smoke toward the sun (smokecommon.slang smokeSun), every frame: the
// smoke rolls out, so it's never in the stored shadow. Its V likewise times
// the sky through the smoke over its hemisphere (smokeSky), a mean over the
// frames kept in the slot's last word (from 19 x slots).
// The raw shadow is the slot's fourth key word: the top bit set, the epoch it
// was made in the next 15, the shadow and how much it may blend in
// the low 16 (rawShadow). The cone's contact hardening stays: a neighbour
// counts only as much as the harder of the two lets (fieldSunCone's soft);
// the hard ray never blends, the rays always. Slopes' texels
// (face 6) aren't on the grid their neighbours' keys would need: unblended.
//
// The sky (skyMain): every listed texel's hemisphere, kSkyRays cosine-weighted
// hard rays in its slice of the frames (params.slices' second byte: cvar
// sky_slices; every frame while it keeps under kSkyYoung, kSkyRaysNew at once
// for a texel without any),
// marched through the field. What each ray sees (V): the sky if it leaves the
// field or ends its kSkyReach above its column's top (times what the leaves
// let through, and the glass's tint's mean); the ground if it hits going down where nothing is over the
// air above the hit (a ray straight up; the ambient's SH has the ground's
// bounce below the horizon already, as if the sun lit it all: a ray up the
// sun's way from there says whether it does, and the blend takes the sun's
// bounce out by the share of the ground seen in shadow);
// nothing if it hits anything else, a roof or a room's floor, however near
// (V runs on smoothly from a wall's foot: no edge at the AO's reach). A solid
// hit within kAOReach is also the AO's, (1 - t / reach) of it. Their means and
// the seen rays' mean direction (the bent normal) are kept in the slot's sky
// words, each tick's rays an average over the last kSkyHistory (cut short
// when the field changes, so an edit shows within a few ticks). The blend
// then takes the same 1-2-1 tent over the face's neighbours and adds the
// sky's share: the ambient at the bent normal (less the shadowed ground's
// sun) times lerp(floor x AO, 1, V),
// the floor (the push's sun.w) standing in for the bounce until there's GI:
// V darkens the corners where there's sky, the AO those of a room. The sky words: [0] the sky's share (R11G11B10);
// [1] the lit ground's share (unorm16), the bent normal's z (half); [2] V (12
// bits), the AO (12), the rays kept (8); [3] the bent normal's x, y (halves).

#include "texelparams.slang"
#include "fieldcommon.slang"
#include "skycommon.slang"
#include "smokecommon.slang"
#include "gicommon.slang"
static const uint kSmokeSkyTexelRays = 8;
static const float kSmokeSkyEase = 0.2;  // a frame's share of the kept smoke sky: ~70 rays' worth, a few frames behind

[shader("compute")]
[numthreads(1, 1, 1)]
void argsMain(uint3 id: SV_DispatchThreadID) {
  list[4] = (list[0] + 63u) / 64u;
  list[5] = 1u;
  list[6] = 1u;
}


// The work lists: each frame the listed texels with sun or sky work to do
// go on their own list (WebBXB's split shading's refresh list), so the
// march's warps are full: a slice of the texels picked from the whole list
// would leave a lane or two busy in nearly every warp, and a warp takes as
// long as its slowest.
uint skyWorkAt() { return params.workAt + 8u + params.mask + 1u; }

[shader("compute")]
[numthreads(64, 1, 1)]
void pickMain(uint3 id: SV_DispatchThreadID) {
  if (id.x >= list[0]) return;
  const uint e = 8u + id.x * 5u;
  const uint slot = list[e];
  const uint packed = list[e + 4u];
  // The sky: rays to fire (skyRaysDue).
  if ((params.flags & 1u) != 0u && skyRaysDue(slot) != 0u) {
    uint at;
    InterlockedAdd(list[skyWorkAt()], 1u, at);
    list[skyWorkAt() + 8u + at] = id.x;
  }
  // Its reflection (texelgi.slang reflectMain): a surface smooth enough to trace, no debug view in
  // the blend (sky_view, gi_view, pbr_view's normals, specular or mirror light: left as it shows it).
  const uint view = (params.flags >> 6) & 3u;
  if ((params.flags & 32u) != 0u && (params.flags & (28u | 256u)) == 0u && (params.giFlags & 6u) == 0u && view != 1u && view != 2u) {
    const uint sw = table[texelRemap((params.mask + 1u) * 28u + slot * 4u + 1u, TEXEL_SLOTS)];
    const float rough = float((sw >> 24) & 127u) / 127.0;
    const bool lobe = (params.flags & 16384u) != 0u;
    if (sw != 0u && rough * rough < (lobe ? kLobeRoughEnd : kReflectRoughEnd)) {
      // texel_quality medium and low: a lobe's texel fires in its turn of every 2 or 3 frames (its
      // key's hash the phase); the resolve passes over a ray not of this frame's, so its
      // neighbours' rays and its history fill the frames between.
      uint at;
      if (!lobe || qualityTurn((table[texelRemap(slot * 4u, TEXEL_SLOTS)] >> 8) + params.frame)) {
        InterlockedAdd(list[reflectWorkAt()], 1u, at);
        list[reflectWorkAt() + 12u + at] = id.x;
      } else {
        InterlockedAdd(list[reflectWorkAt() + 1u], 1u, at);
        list[reflectWorkEnd() - at] = id.x;
      }
    }
  }
  if ((packed >> 31) == 0u) return;  // the sun doesn't reach it
  const float3 p = float3(asfloat(list[e + 1u]), asfloat(list[e + 2u]), asfloat(list[e + 3u]));
  const uint w = table[texelRemap(slot * 4u + 3u, TEXEL_SLOTS)];
  // The store: kept while its epoch is the frame's; stale, marched again in
  // its slice of the frames; none (newly seen, or the sun jumped), or its way
  // to the sun going by an edit this frame, at once.
  const uint epoch = params.epoch & 0x7FFFu, made = (w >> 16) & 0x7FFFu;
  const bool fresh = (w >> 31) == 0u;
  const uint slices = max(params.slices & 0xFFu, 1u);
  bool edited = false;
  for (uint b = 0u; b < params.boxCount; ++b) edited = edited || nearEdit(p, params.sun.xyz, params.boxes[b]);
  if (fresh || edited || (made != epoch && (slot + params.frame) % slices == 0u)) {
    uint at;
    InterlockedAdd(list[params.workAt], 1u, at);
    list[params.workAt + 8u + at] = id.x | (edited ? 0x80000000u : 0u);
  }
}

// The work lists' dispatches.
[shader("compute")]
[numthreads(1, 1, 1)]
void workArgsMain(uint3 id: SV_DispatchThreadID) {
  for (uint k = 0u; k < 2u; ++k) {
    const uint at = k == 0u ? params.workAt : skyWorkAt();
    list[at + 4u] = (list[at] + 63u) / 64u;
    list[at + 5u] = 1u;
    list[at + 6u] = 1u;
  }
  const uint r = reflectWorkAt();
  list[r + 4u] = (list[r] + 63u) / 64u;
  list[r + 5u] = 1u;
  list[r + 6u] = 1u;
  list[r + 8u] = max((list[r] + list[r + 1u] + 63u) / 64u, 1u);  // one at least: it keeps the frame's camera
  list[r + 9u] = 1u;
  list[r + 10u] = 1u;
}

// A texel on the sun's work list, marched.
[shader("compute")]
[numthreads(64, 1, 1)]
void sunMain(uint3 id: SV_DispatchThreadID) {
  if (id.x >= list[params.workAt]) return;
  const uint job = list[params.workAt + 8u + id.x];
  const bool edited = (job >> 31) != 0u;
  const uint e = 8u + (job & 0x7FFFFFFFu) * 5u;
  const uint slot = list[e];
  const float3 p = float3(asfloat(list[e + 1u]), asfloat(list[e + 2u]), asfloat(list[e + 3u]));
  const uint packed = list[e + 4u];
  const float3 n = normalize(float3(snormOf(packed), snormOf(packed >> 8), snormOf(packed >> 16)));
  uint w = table[texelRemap(slot * 4u + 3u, TEXEL_SLOTS)];
  const bool glass = fieldTiles[13] != 0u;
  const uint epoch = params.epoch & 0x7FFFu, made = (w >> 16) & 0x7FFFu;
  const bool fresh = (w >> 31) == 0u;
  const uint slices = max(params.slices & 0xFFu, 1u);
  const uint mode = fieldTiles[8];
  float3 tint = float3(1.0, 1.0, 1.0);
  bool disc = false;  // the tint's rays to fire
  if (mode == 1u) {
    float soft;
    const float v = fieldSunCone(p, n, params.sun.xyz, soft, tint);
    w = rawShadow(v, soft);
    // The disc's rays where the glass may be on the way: new, its cone's own
    // ray or its last tint through glass, the field changed since, or an
    // eighth of the rest an epoch (the sun moving a penumbra onto it).
    const float3 kept = tintOf(table[texelRemap(params.tintAt + slot, TEXEL_SLOTS)]);
    const bool fieldSince = !fresh && ((epoch - made) & 0x7FFFu) > ((epoch - params.fieldEpoch) & 0x7FFFu);
    disc = glass && (fresh || edited || fieldSince || any(abs(tint - 1.0) > 1e-3) || any(abs(kept - 1.0) > 1e-3) || ((slot / slices + epoch) & 7u) == 0u);
  } else if (mode == 0u) {
    w = rawShadow(fieldSunHard(p, n, params.sun.xyz, tint), 0.0);  // hard: never blended
  } else {
    float sum = 0.0;
    float3 tinted = float3(0.0, 0.0, 0.0);
    for (uint i = 0u; i < kSunRays; ++i) {
      float3 rayTint;
      const float v = saturate(fieldSunRay(p, n, params.sun.xyz, i, rayTint));
      sum += v;
      tinted += v * rayTint;
    }
    const float near = sum / float(kSunRays);
    w = rawShadow(near > 0.0 ? near * fieldSunFar(fieldSunReach(p), p) : 0.0, 1.0);
    if (glass && sum > 0.0) tint = tinted / sum;
  }
  if (disc) {
    // The cone's tint: its rays over the glass's disc (glass_sun_size), each as much as it gets through.
    float sum = 0.0;
    float3 tinted = float3(0.0, 0.0, 0.0);
    for (uint i = 0u; i < kSunRays; ++i) {
      float3 rayTint;
      const float v = saturate(fieldSunRay(p, n, params.sun.xyz, i, rayTint, true));
      sum += v;
      tinted += v * rayTint;
    }
    if (sum > 0.0) tint = tinted / sum;
  }
  table[texelRemap(slot * 4u + 3u, TEXEL_SLOTS)] = 0x80000000u | (epoch << 16) | (w & 0xFFFFu);
  if (glass) table[texelRemap(params.tintAt + slot, TEXEL_SLOTS)] = tintBits(tint);
}

// Whether the way to the sun from p (metres) goes within reach of an edit's
// tiles: what the march saw there (the band's metre beside the ray, the
// penumbra's cap) and the disc's rays' spread with the distance.
bool nearEdit(float3 p, float3 L, uint2 box) {
  const float3 lo = (float3(int3(box.x & 2047u, (box.x >> 11) & 1023u, box.x >> 21) - int3(1024, 512, 1024)) - 0.5) * kBlockMetres;
  const float3 hi = (float3(int3(box.y & 2047u, (box.y >> 11) & 1023u, box.y >> 21) - int3(1024, 512, 1024)) + 0.5) * kBlockMetres;
  const float m = 2.0 + asfloat(fieldTiles[9]) * length((lo + hi) * 0.5 - p);
  const float3 inv = 1.0 / (L + float3(L.x >= 0.0 ? 1e-6 : -1e-6, L.y >= 0.0 ? 1e-6 : -1e-6, L.z >= 0.0 ? 1e-6 : -1e-6));
  const float3 t0 = (lo - m - p) * inv, t1 = (hi + m - p) * inv;
  const float3 near = min(t0, t1), far = max(t0, t1);
  return min(far.x, min(far.y, far.z)) >= max(max(near.x, max(near.y, near.z)), 0.0);
}

// The glass's tint in the slot's visibility word, till the blend: the top bit, RGB8.
uint tintBits(float3 t) {
  const uint3 q = fieldTint8(t);
  return 0x80000000u | q.x | (q.y << 8) | (q.z << 16);
}
float3 tintOf(uint w) {
  return (w >> 31) != 0u ? fieldTintOf8(uint3(w & 255u, (w >> 8) & 255u, (w >> 16) & 255u)) : float3(1.0, 1.0, 1.0);
}

// The raw shadow's low 16 bits: what gets through (11 bits) and how much it
// may blend (5 bits, fieldSunCone's soft).
uint rawShadow(float vis, float soft) { return uint(round(saturate(vis) * 2047.0)) | (uint(round(saturate(soft) * 31.0)) << 11); }
float rawVis(uint w) { return float(w & 2047u) / 2047.0; }
float rawSoft(uint w) { return float((w >> 11) & 31u) / 31.0; }

// --- The sky's rays ---

static const uint kSkyRays = 2;        // a texel's slice of the frames (a frame while it has under kSkyYoung)
static const uint kSkyYoung = 32;      // rays kept under which a texel fires every frame (newly seen, the field changed)
static const uint kSkyRaysNew = 8;     // at once, for a texel with none kept
static const uint kSkyHistory = 128;   // the rays a texel's sky averages over
static const float kAOReach = 1.0;     // metres: a hit this near is the AO's (WebBXB's cones' reach)
static const float kSkyReach = 32.0;   // metres: a ray this long that's above its column's top sees the sky

// The sky words' V, AO and count.
float3 skyKept(uint w) { return float3(float(w & 4095u) / 4095.0, float((w >> 12) & 4095u) / 4095.0, float(w >> 24)); }

// The sky's rays a texel fires this frame: kSkyRaysNew with none kept,
// kSkyRays while it keeps under kSkyYoung or in its slice of the frames, else
// none. The field changed: its history cut to 8 (written here, so a texel
// firing none keeps it cut).
uint skyRaysDue(uint slot) {
  const uint at = params.skyAt + slot * 4u;
  const uint kept = table[texelRemap(at + 2u, TEXEL_SLOTS)];
  uint count = kept >> 24;
  if ((params.flags & 2u) != 0u && count > 8u) {
    count = 8u;
    table[texelRemap(at + 2u, TEXEL_SLOTS)] = (kept & 0xFFFFFFu) | (count << 24);
  }
  const uint slices = max((params.slices >> 8) & 0xFFu, 1u);
  return count == 0u ? kSkyRaysNew : (count < kSkyYoung || (slot + params.frame) % slices == 0u ? kSkyRays : 0u);
}

// A texel seen for the first time (a view moved onto it, or its key's block
// changed level: terrain.slang gCoarse) starts from a lit neighbour's sky, not
// from kSkyRaysNew rays: those were noisy and took the history's frames to
// settle, a shimmer over the far texels after every move. Its four neighbours
// on the face at its level, then the block it's in and the texel at its centre
// a level finer; one with a history of kSkyYoung / 2 or more gives its words,
// the count capped at kSkySeedCount so the texel's own rays take over. Axis faces only.
static const uint kSkySeedCount = 16;
uint skySeed(float3 c, uint face) {
  if ((face & 7u) >= 6u) return 0xFFFFFFFFu;
  const uint axis = (face & 7u) >> 1;
  float3 a = float3(0.0, 0.0, 0.0), b = float3(0.0, 0.0, 0.0);
  a[axis == 0u ? 1u : 0u] = 1.0;
  b[axis == 2u ? 1u : 2u] = 1.0;
  const uint level = (face >> 5) & 3u;
  const float size = kTexelMetres * float(keySide(level));
  float3 cands[6];
  uint faces[6];
  cands[0] = c + a * size, cands[1] = c - a * size, cands[2] = c + b * size, cands[3] = c - b * size;
  for (uint i = 0u; i < 4u; ++i) faces[i] = face;
  // The block it's in, a level up (its centre on the coarser grid), and a level down the texel at its centre's corner.
  const float up = kTexelMetres * float(keySide(min(level + 1u, 3u)));
  float3 parent = c;
  parent += a * ((floor(dot(c, a) / up) + 0.5) * up - dot(c, a));
  parent += b * ((floor(dot(c, b) / up) + 0.5) * up - dot(c, b));
  cands[4] = parent;
  faces[4] = level < 3u ? (face & ~(3u << 5)) | ((level + 1u) << 5) : 0xFFu;
  // The finer block at the centre's corner (low's 3-texel block: the texel at its centre).
  const float down = kTexelMetres * float(keySide(level > 0u ? level - 1u : 0u));
  float3 child = c + (a + b) * (kTexelMetres * 0.01);
  child += a * ((floor(dot(child, a) / down) + 0.5) * down - dot(child, a));
  child += b * ((floor(dot(child, b) / down) + 0.5) * down - dot(child, b));
  cands[5] = child;
  faces[5] = level > 0u ? (face & ~(3u << 5)) | ((level - 1u) << 5) : 0xFFu;
  for (uint i = 0u; i < 6u; ++i) {
    if (faces[i] == 0xFFu) continue;
    const uint s = findTexel(texelKey(cands[i], faces[i]));
    if (s == 0xFFFFFFFFu) continue;
    if ((table[texelRemap(params.skyAt + s * 4u + 2u, TEXEL_SLOTS)] >> 24) >= kSkyYoung / 2u) return s;
  }
  return 0xFFFFFFFFu;
}

// A texel on the sky's work list: its rays fired.
[shader("compute")]
[numthreads(64, 1, 1)]
void skyMain(uint3 id: SV_DispatchThreadID) {
  if (id.x >= list[skyWorkAt()]) return;
  const uint e = 8u + list[skyWorkAt() + 8u + id.x] * 5u;
  const uint slot = list[e];
  const uint at = params.skyAt + slot * 4u;
  uint kept = table[texelRemap(at + 2u, TEXEL_SLOTS)];
  uint count = kept >> 24;
  const float3 p = float3(asfloat(list[e + 1u]), asfloat(list[e + 2u]), asfloat(list[e + 3u]));
  const uint packed = list[e + 4u];
  const float3 n = normalize(float3(snormOf(packed), snormOf(packed >> 8), snormOf(packed >> 16)));
  if (count == 0u) {
    // New: a lit neighbour's sky to start from (skySeed).
    const uint seed = skySeed(p, (packed >> 24) & 0x7Fu);
    if (seed != 0xFFFFFFFFu) {
      const uint sa = params.skyAt + seed * 4u;
      const uint sk = table[texelRemap(sa + 2u, TEXEL_SLOTS)];
      count = min(sk >> 24, kSkySeedCount);
      kept = (sk & 0xFFFFFFu) | (count << 24);
      table[texelRemap(at + 1u, TEXEL_SLOTS)] = table[texelRemap(sa + 1u, TEXEL_SLOTS)];
      table[texelRemap(at + 3u, TEXEL_SLOTS)] = table[texelRemap(sa + 3u, TEXEL_SLOTS)];
    }
  }
  const uint k = count == 0u ? kSkyRaysNew : kSkyRays;
  // The face's frame (Duff et al.) and the texel's own turn of the sequence.
  const float sgn = n.z >= 0.0 ? 1.0 : -1.0;
  const float a = -1.0 / (sgn + n.z), b = n.x * n.y * a;
  const float3 tx = float3(1.0 + sgn * n.x * n.x * a, sgn * b, -sgn * n.x);
  const float3 ty = float3(b, sgn + n.y * n.y * a, -n.y);
  const uint shift = texelHash(uint3(table[texelRemap(slot * 4u, TEXEL_SLOTS)], slot, 0u), 0u, 0x5EED5u);
  const float voxel = asfloat(fieldTiles[3]);
  const float3 o = fieldSunOrigin(p, n);
  const int3 tiles = fieldTileCount();
  const float3 D = float3(tiles * kFieldVoxels);
  const int steps = (tiles.x + tiles.y + tiles.z) * kFieldVoxels;
  const float reach = kSkyReach / voxel;
  float sky = 0.0, ao = 0.0, ground = 0.0, groundLit = 0.0;
  float3 bent = float3(0.0, 0.0, 0.0);
  const bool lightUp = params.sun.y > 0.0;
  for (uint i = 0u; i < k; ++i) {
    // R2 (Roberts' plastic-number sequence) in fixed point, turned by the texel's shift.
    const uint idx = params.frame * kSkyRays + i;  // the frame's step of the sequence (a texel takes every slice-th)
    const float u = float((idx * 3242174889u + shift) >> 8) / 16777216.0;
    const float v = float((idx * 2447445413u + (shift * 0x9E3779B9u)) >> 8) / 16777216.0;
    const float r = sqrt(u), phi = 6.2831853 * v;
    const float3 d = tx * (r * cos(phi)) + ty * (r * sin(phi)) + n * sqrt(max(1.0 - u, 0.0));
    const FieldHit h = fieldMarch(o, d, reach, steps, tiles, 0.0);
    float seen = fieldPassOf(h);
    if (h.hit) {
      ao += min(h.t * voxel / kAOReach, 1.0);
      // The ground out in the open (the ambient's lower half: nothing over
      // the air above the hit), else a roof, a wall or a room.
      if (d.y >= 0.0 || (params.giFlags & 1u) != 0u) {
        seen = 0.0;  // with GI, the ground's light is the bounce's (the entries' rays bring it)
      } else {
        const float3 up = o + d * max(h.t - 1.0, 0.0);
        if (fieldMarch(up, float3(0.0, 1.0, 0.0), reach, steps, tiles, 0.0).hit) {
          seen = 0.0;
        } else {
          // Whether the sun (or moon) lights that ground: its bounce is in the ambient's lower half.
          ground += 1.0;
          if (lightUp) {
            const FieldHit s = fieldMarch(up, params.sun.xyz, reach, steps, tiles, 0.0);
            groundLit += s.hit ? 0.0 : fieldPassOf(s);
          }
        }
      }
    } else {
      ao += 1.0;
      // Out of the field, or its reach run out above the roofs: the sky.
      float exit = 1.0e30;
      [unroll] for (int ax = 0; ax < 3; ++ax) {
        if (d[ax] != 0.0) exit = min(exit, ((d[ax] > 0.0 ? D[ax] : 0.0) - o[ax]) / d[ax]);
      }
      if (exit > reach && !fieldAboveTops(o + d * reach)) seen = 0.0;
      if (d.y < 0.0 && seen > 0.0) {  // out of the field below the horizon: lit ground
        ground += 1.0;
        groundLit += 1.0;
      }
    }
    sky += seen;
    bent += d * seen;
  }
  const float fk = float(k);
  const uint was = count;
  count = min(count + k, kSkyHistory);
  const float w = was == 0u ? 1.0 : fk / float(count);
  const float3 old = skyKept(kept);
  const uint b0 = table[texelRemap(at + 3u, TEXEL_SLOTS)], b1 = table[texelRemap(at + 1u, TEXEL_SLOTS)];
  const float3 oldBent = float3(halfValue(b0 & 0xFFFFu), halfValue(b0 >> 16), halfValue(b1 >> 16));
  const float vNew = lerp(old.x, sky / fk, w), aoNew = lerp(old.y, ao / fk, w);
  const float3 bentNew = lerp(oldBent, bent / fk, w);
  // The lit ground's share, over the rays that saw ground (as many of the history's as there were).
  float g = float(b1 & 0xFFFFu) / 65535.0;
  if (was == 0u) g = ground > 0.0 ? groundLit / ground : 1.0;
  else if (ground > 0.0) g = lerp(g, groundLit / ground, min(ground / float(count), 1.0));
  table[texelRemap(at + 2u, TEXEL_SLOTS)] = uint(round(saturate(vNew) * 4095.0)) | (uint(round(saturate(aoNew) * 4095.0)) << 12) | (count << 24);
  table[texelRemap(at + 3u, TEXEL_SLOTS)] = halfBits(bentNew.x) | (halfBits(bentNew.y) << 16);
  table[texelRemap(at + 1u, TEXEL_SLOTS)] = uint(round(saturate(g) * 65535.0)) | (halfBits(bentNew.z) << 16);
}

// A key's slot, or kNoSlot (texeltable.slang's probing, not inserting).
uint findTexel(uint2 key) {
  for (uint i = 0u; i < 128u; ++i) {
    const uint s = (key.x + i) & params.mask;
    const uint check = table[texelRemap(s * 4u, TEXEL_SLOTS)];
    if (check == key.y) return s;
    if (check == 0u) break;
  }
  return 0xFFFFFFFFu;
}

// A texel just come into view, before its own rays are back: its sun by the sun map, whole (a tap,
// hard; with no map, lit), its sky by GI's entry there (a quarter with none: a dark room's corner
// and the open ground are about as far off, and it shows a frame or two).
float sunMapNow(float3 p, float3 n) {
  SunReach r = fieldSunReach(p);
  if (!r.map) return 1.0;
  r.fromM = 0.2, r.spanM = 0.1;
  return sunMapFar(p + n * 0.1, r, true);
}
float skyNow(float3 c, float3 n) {
  const float3 cb = c - n * (giCellMetres() * 0.25);
  const uint level = giLevelOf(cb), face = giFaceOf(n);
  const uint s = giFind(giPatchOf(cb, face, level), face, level);
  return s != kGiNone && giLit(giAt(s)) ? halfValue(gi[giAt(s) + 7u] >> 16) : 0.25;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void blendMain(uint3 id: SV_DispatchThreadID) {
  if (id.x >= list[0]) return;
  const uint e = 8u + id.x * 5u;
  const uint slot = list[e];
  const float3 c = float3(asfloat(list[e + 1u]), asfloat(list[e + 2u]), asfloat(list[e + 3u]));
  const uint packed = list[e + 4u];
  const bool lit = (packed >> 31) != 0u;
  const uint face = (packed >> 24) & 0x7Fu;
  const float3 n = normalize(float3(snormOf(packed), snormOf(packed >> 8), snormOf(packed >> 16)));
  const uint own = table[texelRemap(slot * 4u + 3u, TEXEL_SLOTS)];
  // Just come into view and not marched yet (its job ends a frame or two on: async_queue.h): its
  // neighbours' shadow, else the sun map's, till then.
  const uint step = (params.flags & 262144u) != 0u ? params.frame : params.drawn;  // the blends of it
  const bool unmarched = lit && (own >> 31) == 0u;
  const float soft = unmarched ? 1.0 : lit ? rawSoft(own) : 0.0;
  const bool skyOn = (params.flags & 1u) != 0u;
  float sum = unmarched ? 0.0 : rawVis(own) * 4.0, weight = unmarched ? 0.0 : 4.0;
  // The sky: V, AO and the bent normal, weighted by the tent where there are rays.
  const uint at = params.skyAt + slot * 4u;
  float4 skySum = float4(0.0, 0.0, 0.0, 0.0);  // V, AO, weight, the lit ground
  float3 bentSum = float3(0.0, 0.0, 0.0);
  if (skyOn) {
    const float3 kept = skyKept(table[texelRemap(at + 2u, TEXEL_SLOTS)]);
    if (kept.z > 0.0) {
      const uint b0 = table[texelRemap(at + 3u, TEXEL_SLOTS)], b1 = table[texelRemap(at + 1u, TEXEL_SLOTS)];
      skySum = float4(kept.x, kept.y, 1.0, float(b1 & 0xFFFFu) / 65535.0) * 4.0;
      bentSum = float3(halfValue(b0 & 0xFFFFu), halfValue(b0 >> 16), halfValue(b1 >> 16)) * 4.0;
    }
  }
  // texel_quality medium and low, a key's block: its light's put back at its texels' scale at the read
  // (texelread.slang), so here the shadow and the lights at its corners (each the mean of the blocks that
  // meet there), its light by the face's own normal.
  const bool block = kTexelQuality > 1 && (face >> 5) != 0u;
  const bool lampsOn = (params.flags & 65536u) != 0u;
  float bv[9], bl[9];  // the blocks round it: the sun's visibility, the lights' luminance (-1 none there)
  float bt[9];  // ... and how much of it their glass lets through
  for (int i = 0; i < 9; ++i) bv[i] = bl[i] = bt[i] = -1.0;
  float3 tintSum = float3(0.0, 0.0, 0.0);
  float3 lampNear = float3(0.0, 0.0, 0.0);
  float softNear = 0.0, softOf = 0.0;
  // An axis face's neighbours on its plane (a model's too: its face code + 8,
  // keyed alike), so a model's top isn't each texel's own few rays.
  if ((face & 7u) < 6u && (soft > 0.0 || skyOn || block)) {
    const float stride = kTexelMetres * float(keySide((face >> 5) & 3u));  // a key's block (terrain.slang gCoarse, kTexelQuality)
    const uint axis = (face & 7u) >> 1;
    const float3 a = axis == 0u ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    const float3 b = axis == 2u ? float3(0.0, 1.0, 0.0) : float3(0.0, 0.0, 1.0);
    for (int y = -1; y <= 1; ++y) {
      for (int x = -1; x <= 1; ++x) {
        if (x == 0 && y == 0) continue;
        const uint s = findTexel(texelKey(c + (a * float(x) + b * float(y)) * stride, face));
        if (s == 0xFFFFFFFFu) continue;
        const float tent = float((2 - abs(x)) * (2 - abs(y)));
        if (block) {
          const uint sunWord = table[texelRemap(s * 4u + 3u, TEXEL_SLOTS)];
          if ((sunWord >> 31) != 0u) {
            bv[(y + 1) * 3 + x + 1] = rawVis(sunWord);
            if (fieldTiles[13] != 0u) {
              const float3 t = tintOf(table[texelRemap(params.tintAt + s, TEXEL_SLOTS)]);
              bt[(y + 1) * 3 + x + 1] = dot(t, float3(0.2126, 0.7152, 0.0722));
              tintSum += t * tent;
            }
            softNear += rawSoft(sunWord) * tent, softOf += tent;
          }
          if (lampsOn) {
            const float3 l = rgbValue(table[texelRemap(params.lampAt + s * 2u, TEXEL_SLOTS)]);
            bl[(y + 1) * 3 + x + 1] = dot(l, float3(0.2126, 0.7152, 0.0722));
            lampNear += l;
          }
        }
        if (skyOn) {
          const uint sa = params.skyAt + s * 4u;
          const float3 kept = skyKept(table[texelRemap(sa + 2u, TEXEL_SLOTS)]);
          if (kept.z > 0.0) {
            const uint b0 = table[texelRemap(sa + 3u, TEXEL_SLOTS)], b1 = table[texelRemap(sa + 1u, TEXEL_SLOTS)];
            skySum += float4(kept.x, kept.y, 1.0, float(b1 & 0xFFFFu) / 65535.0) * tent;
            bentSum += float3(halfValue(b0 & 0xFFFFu), halfValue(b0 >> 16), halfValue(b1 >> 16)) * tent;
          }
        }
        if (soft <= 0.0) continue;
        const uint w = table[texelRemap(s * 4u + 3u, TEXEL_SLOTS)];
        if ((w >> 31) == 0u) continue;  // no shadow kept
        // As much as the harder of the two lets: a contact edge stays hard on both sides.
        const float k = tent * (unmarched ? 1.0 : min(soft, rawSoft(w)));
        sum += rawVis(w) * k;
        weight += k;
      }
    }
  }
  float sunVis = 0.0, blockSmoke = 1.0, blockPassed = 1.0;  // (blockPassed: of the sun, for the light leaving the block)
  float3 sunTint = float3(1.0, 1.0, 1.0);
  if (lit) {
    // The shadow, and the glass's tint (sunMain) into the sun's share.
    const uint sd = params.data + slot * 4u;
    const uint tw = fieldTiles[13] != 0u ? table[texelRemap(params.tintAt + slot, TEXEL_SLOTS)] : 0u;
    // The cloud spells' smoke on the way, every frame (it rolls out and drifts; never stored).
    float vis = weight > 0.0 ? sum / weight : sunMapNow(c, n);
    const float smoke = vis > 0.0 && clouds.head.y > 0.5 ? smokeSun(c + n * 0.01, params.sun.xyz) : 1.0;
    bv[4] = unmarched ? vis : rawVis(own);
    softNear += soft * 4.0, softOf += 4.0;
    vis *= smoke;
    blockSmoke = smoke;
    table[texelRemap(sd + 3u, TEXEL_SLOTS)] = asuint(block ? bv[4] : vis);
    sunVis = vis;
    if ((tw >> 31) != 0u) sunTint = tintOf(tw);
    if (block) {
      // How much gets through is drawn between the blocks at the read; the colour is theirs all round, at a luminance of 1.
      blockPassed = bt[4] = dot(sunTint, float3(0.2126, 0.7152, 0.0722));
      tintSum += sunTint * 4.0;
      sunTint = tintSum / max(dot(tintSum, float3(0.2126, 0.7152, 0.0722)), 1e-4);
    }
    if ((tw >> 31) != 0u || block) {
      const uint w1 = table[texelRemap(sd + 1u, TEXEL_SLOTS)], w2 = table[texelRemap(sd + 2u, TEXEL_SLOTS)];
      const float3 sun = float3(halfValue(w1 >> 16), halfValue(w2 & 0xFFFFu), halfValue(w2 >> 16)) * sunTint * (block ? smoke : 1.0);
      table[texelRemap(sd + 1u, TEXEL_SLOTS)] = (w1 & 0xFFFFu) | (halfBits(sun.r) << 16);
      table[texelRemap(sd + 2u, TEXEL_SLOTS)] = halfBits(sun.g) | (halfBits(sun.b) << 16);
    }
  }
  // The sky's share, occluded, into the colour.
  float V = 1.0, ao = 1.0, groundLit = 1.0;
  float3 bentDir = n;
  if (skyOn && skySum.z <= 0.0) V = skyNow(c, n);
  if (skySum.z > 0.0) {
    V = skySum.x / skySum.z;
    ao = skySum.y / skySum.z;
    groundLit = skySum.w / skySum.z;
    const float len = length(bentSum);
    if (len > 1e-4) bentDir = bentSum / len;
  }
  // PBR (pbr.slang): the texel's surface (its slot's surface words; 0, none);
  // the bent normal turned as the normal map turns the face's, and V by the
  // way the open sky lies (the bent normal as its first moment's way,
  // gicommon.slang giTilt): a bump turned toward the open side sees more of
  // it, one turned toward the wall over it less, so bumps show in shade too.
  const uint surfAt = (params.mask + 1u) * 28u + slot * 4u;
  const uint surfBits = (params.flags & 32u) != 0u ? table[texelRemap(surfAt + 1u, TEXEL_SLOTS)] : 0u;
  const Pbr pb = pbrFromBits(table[texelRemap(surfAt, TEXEL_SLOTS)], surfBits, n, normalize(sky.camera.xyz - c));
  if (pb.on) {
    if (skySum.z > 0.0 && !block) V *= giTilt(bentDir, n, pb.n);
    if (!block) bentDir = normalize(bentDir + pb.n - n);
  }
  // The sky through the cloud spells' smoke over its hemisphere (smokecommon.slang
  // smokeSky): a frame's rays, turned each frame, into a mean kept in the slot
  // (unorm16, and the frame it was kept in: a texel not seen last frame starts again).
  if (clouds.head.y > 0.5) {
    const uint sw = 19u * (params.mask + 1u) + slot, kept = table[texelRemap(sw, TEXEL_SLOTS)];
    const float now = smokeSky(c + n * 0.01, n, kSmokeSkyTexelRays, step);
    const bool going = (kept >> 16) == ((step - 1u) & 0xFFFFu);
    const float s = going ? lerp(float(kept & 0xFFFFu) / 65535.0, now, kSmokeSkyEase) : now;
    table[texelRemap(sw, TEXEL_SLOTS)] = ((step & 0xFFFFu) << 16) | uint(round(saturate(s) * 65535.0));
    V *= s;
  }
  const uint d = params.data + slot * 4u;
  const uint lightAt = params.data / 4u * 20u + slot;  // the texel's light, for GI's rays (texelcache.slang)
  // GI's bounce: the entries round it (gicommon.slang), darkened where the
  // texel is more shut in than their middles (its AO against theirs), eased
  // at the texel (its slot's word 23, 0 when it's new: texeltable.slang
  // evictMain) so an entry's update or a new one doesn't flicker.
  float3 bounce = float3(0.0, 0.0, 0.0);
  const bool giOn = (params.giFlags & 1u) != 0u;
  if (giOn) {
    const uint bw = params.data / 4u * 23u + slot;
    const uint kept = table[texelRemap(bw, TEXEL_SLOTS)];
    // Read every period frames (the entries change only in their slices: a power of
    // two at most GI's slices, up to 4), in turn by slot, eased as often per frame.
    const uint slices = (params.giFlags >> 8) & 255u;
    const uint period = slices >= 4u ? 4u : slices >= 2u ? 2u : 1u;
    if (kept == 0u || ((step + slot) & (period - 1u)) == 0u) {
      float aoE;
      float3 now = float3(0.0, 0.0, 0.0);
      if (giBounceAt(c, n, block ? n : pb.n, now, aoE)) now *= min(ao / max(aoE, 0.05), 1.0);  // at the bumped normal
      const float ease = 1.0 - pow(1.0 - kGiTexelEase, float(period));
      bounce = kept != 0u ? lerp(rgbValue(kept), now, ease) : now;
      table[texelRemap(bw, TEXEL_SLOTS)] = rgbBits(bounce);
    } else {
      bounce = rgbValue(kept);
    }
  }
  const uint pbrView = (params.flags >> 6) & 3u;
  const bool mirrorView = (params.flags & 256u) != 0u;
  const bool sunGlassView = ((params.flags >> 11) & 7u) == 5u;
  if ((params.flags & 28u) != 0u || (params.giFlags & 6u) != 0u || pbrView == 1u || pbrView == 2u || mirrorView || sunGlassView || traceView() != 0u) {
    // sky_view: V, the AO or the lit ground, grey; gi_view: the bounce on grey (albedo 0.5), the entries' light;
    // pbr_view: the bumped normal, the specular (F0's luminance, alpha, metal), the mirror light on grey
    // (texellamp.slang lampMain left it in the highlights' word); trace_view: the texels, or what their rays hit.
    float3 g = float3(1.0, 1.0, 1.0) * (((params.flags & 4u) != 0u ? V : (params.flags & 8u) != 0u ? ao : groundLit) * 0.3);  // tone mapped mid grey at 1
    if (pbrView == 1u) g = (pb.n * 0.5 + 0.5) * 0.3;
    if (pbrView == 2u) g = float3(dot(pb.f0, float3(0.2126, 0.7152, 0.0722)), pbrAlpha(pb), pb.metal ? 1.0 : 0.0) * 0.3;
    if (mirrorView) g = rgbValue(table[texelRemap(params.lampAt + slot * 2u + 1u, TEXEL_SLOTS)]);
    if (sunGlassView) g = sunTint * (sunVis * 0.3);  // glass_view sun: the sun's visibility times the glass's tint and caustics
    if (traceView() == 1u) g = traceTexelColour(table[texelRemap(slot * 4u, TEXEL_SLOTS)]);
    if (traceHitView()) {  // texelgi.slang reflectMain leaves what its ray hit where a mirror's light goes
      const uint ra = (params.mask + 1u) * 32u + slot * 4u;
      const bool fired = pb.on && (params.flags & 131072u) != 0u && pbrRayShareFor(pb, (params.flags & 16384u) != 0u) > 0.0 &&
                         ((table[texelRemap(ra + 3u, TEXEL_SLOTS)] >> 16) & 63u) != 0u;
      g = fired ? lobeKeptValue(table[texelRemap(ra + 2u, TEXEL_SLOTS)]) : kTraceViewNone * (1.0 + 0.5 * n.y + 0.25 * n.x);
    }
    if ((params.giFlags & 2u) != 0u) g = bounce * (params.giStrength * 0.5 / kGiPi);
    if ((params.giFlags & 4u) != 0u) {
      const float3 cb = c - n * (giCellMetres() * 0.25);
      const uint level = giLevelOf(cb);
      const uint s = giFind(giPatchOf(cb, giFaceOf(n), level), giFaceOf(n), level);
      g = s != kGiNone && giLit(giAt(s)) ? rgbValue(gi[giAt(s) + 5u]) : float3(0.0, 0.0, 0.0);
    }
    table[texelRemap(d, TEXEL_SLOTS)] = halfBits(g.r) | (halfBits(g.g) << 16);
    table[texelRemap(d + 1u, TEXEL_SLOTS)] = halfBits(g.b);
    table[texelRemap(d + 3u, TEXEL_SLOTS)] = 0u;
    table[texelRemap(lightAt, TEXEL_SLOTS)] = rgbBits(g);
    if (block) table[texelBlockAt(slot, TEXEL_SLOTS)] = (table[texelBlockAt(slot, TEXEL_SLOTS)] & 1023u) | 0x40000000u;  // as it is, not times the art (texelread.slang)
    return;  // (the sun's share stays: its visibility is 0)
  }
  const float3 part = rgbValue(table[texelRemap(at, TEXEL_SLOTS)]);
  const uint w0 = table[texelRemap(d, TEXEL_SLOTS)], w1 = table[texelRemap(d + 1u, TEXEL_SLOTS)];
  float3 base = float3(halfValue(w0 & 0xFFFFu), halfValue(w0 >> 16), halfValue(w1 & 0xFFFFu));
  // The lights and the mirror light (texellamp.slang) on what they light, their highlights below.
  if (lampsOn && !block) base += rgbValue(table[texelRemap(surfAt + 3u, TEXEL_SLOTS)]) * rgbValue(table[texelRemap(params.lampAt + slot * 2u, TEXEL_SLOTS)]);
  float3 leaving = base;  // without gi_strength's gain: the light GI's rays bring back stays physical
  float3 way = n;  // the ambient's, for the block's texels
  float3 reflected = float3(0.0, 0.0, 0.0);
  if (any(part > 0.0)) {
    // The ambient at the bent normal, less the sun's bounce off ground in
    // shadow; the floor stands in for the bounce where GI is off (with it, gi_floor's little).
    const float3 amb = max(skyIrradiance(bentDir) - skyGroundLights(bentDir) * (1.0 - groundLit), float3(0.0, 0.0, 0.0));
    leaving = base + part * (amb * lerp((giOn ? params.giFloor : params.sun.w) * ao, 1.0, V) + bounce);
    way = bentDir * (dot(amb, float3(0.2126, 0.7152, 0.0722)) * V) + n * (dot(bounce, float3(0.2126, 0.7152, 0.0722)) + 1e-4);
    base = leaving + part * bounce * (params.giStrength - 1.0);
  }
  if (pb.on) {
    // PBR's specular, into the colour, not the light leaving it (GI's rays
    // read that: a highlight goes with the view). The lights' highlights
    // (texellamp.slang), the sun's under its shadow and tint, and the
    // reflection's ambient part: the sky at R, occluded as the sky is, and
    // the bounce; the rest the rays' (texelgi.slang reflectResolveMain keeps their light in the
    // slot's lobe words; the ambient's whole till one has come back).
    float3 spec = (lampsOn ? rgbValue(table[texelRemap(params.lampAt + slot * 2u + 1u, TEXEL_SLOTS)]) : float3(0.0, 0.0, 0.0)) + rgbValue(table[texelRemap(surfAt + 2u, TEXEL_SLOTS)]) * (sunVis * sunTint);
    const float3 env = skyIrradiance(pbrReflect(pb, n)) * lerp((giOn ? params.giFloor : params.sun.w) * ao, 1.0, V) +
                       bounce * params.giStrength;
    float share = (params.flags & 131072u) != 0u ? pbrRayShareFor(pb, (params.flags & 16384u) != 0u) : 0.0;
    if (share > 0.0) {
      const uint ra = (params.mask + 1u) * 32u + slot * 4u;
      if (((table[texelRemap(ra + 3u, TEXEL_SLOTS)] >> 16) & 63u) != 0u) spec += pb.F * share * lobeKeptValue(table[texelRemap(ra + 2u, TEXEL_SLOTS)]);
      else share = 0.0;
    }
    spec += pb.F * env * ((1.0 - share) / kPbrPi);
    if (block) {
      // Its texels' own surfaces reflect it (texelread.slang blockLight): what there is to reflect, F aside, at the face's normal.
      const float3 flatEnv = skyIrradiance(pbrReflect(pbrTurned(pb, n), n)) * lerp((giOn ? params.giFloor : params.sun.w) * ao, 1.0, V) +
                             bounce * params.giStrength;
      reflected = flatEnv * ((1.0 - share) / kPbrPi);
      if (share > 0.0) reflected += share * lobeKeptValue(table[texelRemap((params.mask + 1u) * 32u + slot * 4u + 2u, TEXEL_SLOTS)]);
      if (lampsOn) reflected += rgbValue(table[texelRemap(params.lampAt + slot * 2u + 1u, TEXEL_SLOTS)]) / max(pb.F, float3(0.02, 0.02, 0.02));
      spec = float3(0.0, 0.0, 0.0);
    }
    if (pbrView == 3u) {  // pbr_view reflect: what the specular adds, alone (the sun's share off)
      base = spec;
      table[texelRemap(d + 3u, TEXEL_SLOTS)] = 0u;
    } else {
      base += spec;
    }
  }
  table[texelRemap(d, TEXEL_SLOTS)] = halfBits(base.r) | (halfBits(base.g) << 16);
  table[texelRemap(d + 1u, TEXEL_SLOTS)] = halfBits(base.b) | (w1 & 0xFFFF0000u);
  if (block) {
    const uint x = texelBlockAt(slot, TEXEL_SLOTS);
    const float3 ownLamp = lampsOn ? rgbValue(table[texelRemap(params.lampAt + slot * 2u, TEXEL_SLOTS)]) : float3(0.0, 0.0, 0.0);
    bl[4] = dot(ownLamp, float3(0.2126, 0.7152, 0.0722));
    lampNear += ownLamp;
    if (!lit) bv[4] = 0.0;
    if (!lit) bt[4] = 1.0;
    float cv[4], cl[4], most = bl[4];
    uint passes = blockPassBits(bt[4]) << 24u;
    for (int k = 0; k < 4; ++k) {
      float v = 0.0, vn = 0.0, l = 0.0, ln = 0.0, t = 0.0, tn = 0.0;
      for (int q = 0; q < 4; ++q) {
        const int i = ((k >> 1) + (q >> 1)) * 3 + (k & 1) + (q & 1);
        if (bv[i] >= 0.0) v += bv[i], vn += 1.0;
        if (bl[i] >= 0.0) l += bl[i], ln += 1.0;
        if (bt[i] >= 0.0) t += bt[i], tn += 1.0;
      }
      cv[k] = v / max(vn, 1.0);
      cl[k] = l / max(ln, 1.0);
      passes |= blockPassBits(t / max(tn, 1.0)) << (6u * uint(k));
      most = max(most, cl[k]);
    }
    uint corners = 0u, lamps = 0u;
    for (uint k = 0u; k < 4u; ++k) {
      corners |= uint(round(saturate(cv[k]) * 255.0)) << (8u * k);
      if (most > 0.0) lamps |= uint(round(cl[k] / most * 63.0)) << (6u * k);
    }
    if (most > 0.0) lamps |= uint(round(bl[4] / most * 63.0)) << 24u;
    const float3 lampPart = rgbValue(table[texelRemap(surfAt + 3u, TEXEL_SLOTS)]);
    const float3 lampMost = most > 0.0 ? lampNear * (most / max(dot(lampNear, float3(0.2126, 0.7152, 0.0722)), 1e-9)) * lampPart : float3(0.0, 0.0, 0.0);
    leaving = (leaving + lampPart * ownLamp) * pb.kd;
    table[x + 1u] = corners;
    table[x + 2u] = lamps;
    table[x + 3u] = rgbBits(lampMost);
    table[x + 5u] = rgbBits(reflected);
    table[x + 9u] = passes;
    // The light leaving it, all its texels': their cards' and rigs' shadow's mean.
    const uint side = uint(kTexelQuality), c0 = table[x + 7u], c1 = table[x + 8u];
    float cards = 0.0;
    for (uint k = 0u; k < side * side; ++k) cards += float((k < 5u ? c0 >> (6u * k) : c1 >> (6u * (k - 5u))) & 63u);
    blockPassed *= cards / (63.0 * float(side * side));
    table[x + 6u] = lit && pb.on ? rgbBits(skyLight(params.sunLight) * sunTint * blockSmoke) : 0u;
    table[x] = (table[x] & 1023u) | (uint(round(softNear / max(softOf, 1.0) * 15.0)) << 10) | (octByte(way) << 14) | 0x80000000u;
  }
  // The light leaving the texel (the view's parts aren't in it): the colour and the sun's share.
  const uint w2 = table[texelRemap(d + 2u, TEXEL_SLOTS)];
  const float3 sun = lit ? float3(halfValue(w1 >> 16), halfValue(w2 & 0xFFFFu), halfValue(w2 >> 16)) * (asfloat(table[texelRemap(d + 3u, TEXEL_SLOTS)]) * (block ? saturate(dot(n, params.sun.xyz)) * blockPassed : 1.0)) * (block ? pb.kd : float3(1.0, 1.0, 1.0))
                         : float3(0.0, 0.0, 0.0);
  table[texelRemap(lightAt, TEXEL_SLOTS)] = rgbBits(leaving + sun);
}
