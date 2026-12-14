#pragma once

// --- The texel cache: the visible-texel table (Tier B; render/terrain.h has the passes) ---
//
// WebBXB's visible-texel table: every visible texel shaded once a frame.
//   1. The key pass: each pixel of the opaque terrain and models writes its
//      texel's key (two independent hashes of the texel's centre, face and
//      kind) and depth.
//   2. texeltable.slang: each pixel finds its key's slot in the table
//      (linear probing from the first hash, the second the check), and the
//      lowest pixel index claims it.
//   3. The shade pass: the same faces again; a fragment whose texel this
//      pixel claimed shades in full and writes the slot's colour.
//   4. texelread.slang: each pixel takes its slot's colour.
// A merge needs both hashes to collide. Colours are shaded again every frame;
// the table's slots last while their texels are seen, for the sun's rays.

// The table: per slot its check (0 empty), the pixel that claimed it (the
// lowest index, inverted: texeltable.slang), and its RGB float bits.
[[vk::binding(16, 0)]] RWStructuredBuffer<uint> texelTable;  // keys, then data (below)
// The same table four words at a time: the shade pass writes a slot's block's first 16 words
// (texelslot.slang: data, surface, view's parts, lights' part, light, sky) as four stores, not 16.
[[vk::binding(16, 0)]] RWStructuredBuffer<uint4> texelTable4;
[[vk::binding(17, 0)]] RWStructuredBuffer<uint> pixelSlot;   // per pixel: its slot, or kNoSlot

static const uint kNoSlot = 0xFFFFFFFFu;

#include "texelkey.slang"
#include "pbr.slang"
#include "texelslot.slang"
#define TEXEL_SLOTS (uint(params.misc.z) / 4u)



// The table's layout: keys first, 4 a slot (its check, 0 empty; the pixel
// that claimed it, inverted; the frame it was last seen; the sun's rays,
// texelsun.slang); then from misc.z (4 x slots) the data, 4 a slot: the colour but for the field's sun
// and the sky (rgb as halves), the sun's share before its shadow (rgb), the
// shadow's visibility (texelsun.slang); from 2 misc.z the lights' shadows
// (fieldlamp.slang), 4 a slot (lanes 0-3; 4-7 from 6 misc.z); from 3 misc.z the sky, 4 a slot: the sky's
// share before its occlusion (R11G11B10) and the rays' history
// (texelsun.slang skyMain); from 4 misc.z the glass's tint on the sun's
// way, 1 a slot (texelsun.slang sunMain); from 17 misc.z / 4 the lights'
// part, 2 a slot: what they'd light (rgb as halves; the fourth half 1 with
// the cards), for texellamp.slang; from 19 misc.z / 4 the sky through the
// smoke (blendMain); from 20 misc.z / 4 the texel's light (R11G11B10: what
// leaves it, without the view's parts; blendMain), which GI's rays read where
// they hit it (texelgi.slang); from 21 misc.z / 4 the view's parts, its
// light times the first (the aerial's transmittance and the interiors'
// darkening) plus the second (the aerial's own), R11G11B10 each; from 28 x
// slots PBR's surface, 4 a slot (pbr.slang). The colours
// and parts above are the light's, without them: the read puts them on. The list: [0] the count, [4..6] the kernels'
// dispatch, then 5 words a texel from 8: slot, centre xyz, normal (snorm8 x 3)
// and its key's face code (the top 8 bits; the top bit set when the sun
// reaches it). Every texel shaded is listed, for its sky.
[[vk::binding(18, 0)]] RWStructuredBuffer<uint> texelList;

// The shade pass: whether this fragment is the one to shade its texel's slot
// (this pixel claimed it, and it's the texel the key pass saw here).
bool texelClaimed(float2 frag, uint widthTag, uint2 key, out uint slot) {
  const uint pixel = uint(frag.y) * (widthTag & 8191u) + uint(frag.x);
  slot = pixelSlot[pixel];
  return slot != kNoSlot && texelTable[texelRemap(slot * 4u, TEXEL_SLOTS)] == key.y &&
         texelTable[texelRemap(slot * 4u + 1u, TEXEL_SLOTS)] == texelClaim(pixel, widthTag >> 13);
}

// The relight (texel_relight_ms; list word 1 the period P in frames, the
// CPU's): a claimed texel lit within P frames keeps its light from then (its
// data words hold the blend's and reflections' last), unless it's its turn
// (one frame in P, its phase by its slot, so the view's texels spread over the
// frames). It isn't listed, so the sun, sky, lights, blend and reflections
// pass it over too. At P frames of a few ms nothing shows: the lag is under a
// 120 Hz frame. A new slot, an evicted one and a restart (the world changed,
// the sun jumped: texeltable.slang evictMain) have no stamp and are lit at once.
bool texelFresh(uint slot) {
  const uint period = texelList[1];
  if (period <= 1u) return false;
  const uint lit = texelTable[texelRemap(uint(params.misc.z) / 4u * 28u + slot * 4u + 3u, TEXEL_SLOTS)];
  if (lit == 0u) return false;
  const uint tag = (uint(params.misc.y) >> 13) & 511u;
  const uint age = (tag - lit) & 511u;
  return age < 2u * period && (tag + slot * 7u) % period != 0u;
}

// The slot's colour but for the field's sun and the sky, the sun's share and
// the sky's; listed for texelsun.slang (the sun marched only where it
// reaches: else its visibility is 0, never read as more).
// The slot's block's first 16 words in four stores (texelslot.slang's order), the
// texel listed. The sky's other three words are the sky pass's (kept as they were).
void texelStore(uint slot, float3 base, float3 sun, float3 sky, float3 lamp, bool lampCards, float3 centre, float3 n, uint face,
                float3 view, float3 aerial, Pbr p, float3 sunSpec) {
  const uint slots = uint(params.misc.z) / 4u;
  const uint q = (slots + slot * (kTexelBlock / 4u));  // the block in uint4s (4 x slots words = slots uint4s)
  texelTable4[q] = uint4(halfBits(base.r) | (halfBits(base.g) << 16), halfBits(base.b) | (halfBits(sun.r) << 16),
                         halfBits(sun.g) | (halfBits(sun.b) << 16), asuint(0.0));
  texelTable4[q + 1u] = uint4(p.on ? pbrNormalBits(p.n) : 0u, pbrSurfaceBits(p), p.on ? rgbBits(sunSpec) : 0u,
                              ((uint(params.misc.y) >> 13) & 511u) | 512u);  // when it was lit (texelFresh)
  texelTable4[q + 2u] = uint4(rgbBits(view), rgbBits(aerial), halfBits(lamp.r) | (halfBits(lamp.g) << 16),
                              halfBits(lamp.b) | (lampCards ? 0x10000u : 0u));
  // The light and the sky's first word. A texel lit before keeps its light
  // from the last blend: the reflection rays and glass's trace run before
  // this frame's blend (TerrainPass) and read it, and this frame's base alone
  // (no sun, no sky) drew glass and reflections black. A new one (its light
  // 0: texeltable.slang evictMain clears it) has base till the blend
  // (texelsun.slang): hits see at least this.
  const uint w = 4u * q + 12u;
  if (texelTable[w] == 0u) texelTable[w] = rgbBits(base);
  texelTable[w + 1u] = rgbBits(sky);
  if (any(sun > 0.0)) face |= 0x80u;
  uint i;
  InterlockedAdd(texelList[0], 1u, i);
  const uint e = 8u + i * 5u;
  texelList[e] = slot;
  texelList[e + 1u] = asuint(centre.x);
  texelList[e + 2u] = asuint(centre.y);
  texelList[e + 3u] = asuint(centre.z);
  const int3 qn = int3(round(clamp(n, -1.0, 1.0) * 127.0));
  texelList[e + 4u] = uint(qn.x & 255) | (uint(qn.y & 255) << 8) | (uint(qn.z & 255) << 16) | (face << 24);
}


// Set by the shade pass: shade() leaves the field's march and the lights out and keeps the
// sun's share here, and the sky's before its occlusion (the colour it
// returns has neither).
static bool gDeferSun = false;
static float3 gSunPart = float3(0.0, 0.0, 0.0);
static float3 gSkyPart = float3(0.0, 0.0, 0.0);
// And the lights' part (texellamp.slang lights the texel), with the cards or not.
static float3 gLampPart = float3(0.0, 0.0, 0.0);
static bool gLampCards = false;

// PBR (pbr.slang), set by the shade pass: the texel's surface and the sun's
// highlight on it before its shadow; into the slot's surface words.
static Pbr gPbr = pbrOff(float3(0.0, 1.0, 0.0));
static float3 gSunSpec = float3(0.0, 0.0, 0.0);
void texelStoreSurface(uint slot, Pbr p, float3 sunSpec) {
  const uint at = uint(params.misc.z) / 4u * 28u + slot * 4u;
  texelTable[texelRemap(at, TEXEL_SLOTS)] = p.on ? pbrNormalBits(p.n) : 0u;
  texelTable[texelRemap(at + 1u, TEXEL_SLOTS)] = pbrSurfaceBits(p);
  texelTable[texelRemap(at + 2u, TEXEL_SLOTS)] = p.on ? rgbBits(sunSpec) : 0u;
  texelTable[texelRemap(at + 3u, TEXEL_SLOTS)] = 0u;
}

// The key pass's target.
struct KeyOut {
  uint2 key : SV_Target0;
  uint far : SV_Target1;  // the art's far filtering on the texel's colour, R11G11B10 (terrain.slang artFarRatio)
};
