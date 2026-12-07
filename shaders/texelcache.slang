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
[[vk::binding(17, 0)]] RWStructuredBuffer<uint> pixelSlot;   // per pixel: its slot, or kNoSlot

static const uint kNoSlot = 0xFFFFFFFFu;

#include "texelkey.slang"
#include "pbr.slang"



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
bool texelClaimed(float2 frag, uint width, uint2 key, out uint slot) {
  const uint pixel = uint(frag.y) * width + uint(frag.x);
  slot = pixelSlot[pixel];
  return slot != kNoSlot && texelTable[slot * 4u] == key.y && texelTable[slot * 4u + 1u] == ~pixel;
}

// The slot's colour but for the field's sun and the sky, the sun's share and
// the sky's; listed for texelsun.slang (the sun marched only where it
// reaches: else its visibility is 0, never read as more).
void texelStore(uint slot, float3 base, float3 sun, float3 sky, float3 lamp, bool lampCards, float3 centre, float3 n, uint face,
                float3 view, float3 aerial) {
  const uint d = uint(params.misc.z) + slot * 4u;
  const uint slots = uint(params.misc.z) / 4u;
  texelTable[slots * 20u + slot] = rgbBits(base);  // till the blend (texelsun.slang): hits see at least this
  texelTable[slots * 21u + slot * 2u] = rgbBits(view);
  texelTable[slots * 21u + slot * 2u + 1u] = rgbBits(aerial);
  texelTable[d] = halfBits(base.r) | (halfBits(base.g) << 16);
  texelTable[d + 1u] = halfBits(base.b) | (halfBits(sun.r) << 16);
  texelTable[d + 2u] = halfBits(sun.g) | (halfBits(sun.b) << 16);
  texelTable[d + 3u] = asuint(0.0);
  const uint s = uint(params.misc.z) * 3u + slot * 4u;
  texelTable[s] = rgbBits(sky);
  const uint l = uint(params.misc.z) / 4u * 17u + slot * 2u;
  texelTable[l] = halfBits(lamp.r) | (halfBits(lamp.g) << 16);
  texelTable[l + 1u] = halfBits(lamp.b) | (lampCards ? 0x10000u : 0u);
  if (any(sun > 0.0)) face |= 0x80u;
  uint i;
  InterlockedAdd(texelList[0], 1u, i);
  const uint e = 8u + i * 5u;
  texelList[e] = slot;
  texelList[e + 1u] = asuint(centre.x);
  texelList[e + 2u] = asuint(centre.y);
  texelList[e + 3u] = asuint(centre.z);
  const int3 q = int3(round(clamp(n, -1.0, 1.0) * 127.0));
  texelList[e + 4u] = uint(q.x & 255) | (uint(q.y & 255) << 8) | (uint(q.z & 255) << 16) | (face << 24);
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
  texelTable[at] = p.on ? pbrNormalBits(p.n) : 0u;
  texelTable[at + 1u] = pbrSurfaceBits(p);
  texelTable[at + 2u] = p.on ? rgbBits(sunSpec) : 0u;
  texelTable[at + 3u] = 0u;
}

// The key pass's target.
struct KeyOut {
  uint2 key : SV_Target0;
  uint far : SV_Target1;  // the art's far filtering on the texel's colour, R11G11B10 (terrain.slang artFarRatio)
};
