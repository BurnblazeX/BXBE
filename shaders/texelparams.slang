#pragma once

// --- The texel cache's kernels' push constants and bindings (texelsun.slang, texellamp.slang) ---
#include "scale.slang"
#include "texelkey.slang"
#include "pbr.slang"
#include "texelslot.slang"
#define TEXEL_SLOTS (params.mask + 1u)

struct Params {
  float4 sun;    // xyz toward the sun; w the sky's floor (the ambient where none is seen)
  uint data;     // where the slots' data start in the table (4 x slots)
  uint frame;    // a count of the lighting (a frame's rays, or a job of them on the compute queue): whose slice it is
  uint epoch;    // the sun store's (15 bits): what the stored sun depends on changed when it moved on
  uint mask;     // the table's slots less one
  uint skyAt;    // where the slots' sky words start (12 x slots)
  uint slices;   // the sun's slices (low 8 bits), the sky's (next 8): a stale texel's sun, a texel's sky rays, a frame in so many
  uint flags;    // 1 the sky's occlusion on; 2 the field changed (the sky's histories cut short); 4 / 8 / 16 show V / the AO / the lit ground;
                 // 32 PBR on (pbr.slang); bits 6-7 pbr_view (1 the normals, 2 the specular, 3 what it adds); 256 pbr_view mirror;
                 // 512 glass_layers 2 (glassMain: a second pane refracted), 1024 glass_dispersion;
                 // bits 11-13 glass_view (1 path, 2 thickness, 3 through, 4 reflect: glassMain; 5 sun: blendMain);
                 // 16384 reflect_rough (texelgi.slang reflectMain / reflectResolveMain: the lobe's rays);
                 // 32768 the cards shadow the lights; 65536 the lights' words are kept up (texellamp.slang runs); 131072 the reflections' are;
                 // 262144 a texel is blended once a job, not every frame (texelcache.slang texelFresh);
                 // bits 19-21 trace_view (traceView: 1 the texels, 2 the reflection rays' hits' colour, 3 their distance, 4 their faces)
  uint tintAt;   // where the slots' glass tints start (16 x slots)
  uint fieldEpoch;  // the epoch the field was last built in (the glass's tint: its disc rays again)
  uint boxCount;   // the edits this frame (render/texel_cache.cpp kSunEditBoxes at most)
  uint workAt;     // where in the list the sun's work list starts (the sky's after it: 8 + slots on)
  uint lampAt;   // where the slots' lamp parts start (17 x slots: texellamp.slang)
  float sunLight;  // the sun's (or moon's) luminance: skyLight's (GI's entries, texelgi.slang)
  uint giMask;     // GI's surface cache: its slots less one (gicommon.slang)
  uint giFlags;    // 1 GI on; 2 / 4 show the bounce / the entries; the second byte its slices (gi_slices)
  float giStrength;  // a gain on the bounce the texels show (gi_strength; the light that goes round stays physical)
  float giFloor;    // the sky's floor with GI on (gi_floor): a little of the ambient however shut in
  uint giPad;      // where the glass's list starts in the list (texellamp.slang glassLampMain: render/terrain.h glassAt)
  uint drawn;      // a count of the frames drawn (frame's when the rays run in each): the glass's tags, what the blend eases
  uint2 boxes[4];  // their tiles (world blocks), each corner x + 1024 | (y + 512) << 11 | (z + 1024) << 21
};
[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> table;
// [0] count, [4..6] the dispatch, then 5 a texel from 8; then from
// params.workAt the work lists (pickMain), the sun's then the sky's: [0] the
// count, [4..6] its dispatch, from 8 the list's indices (the sun's: the top bit, edited).
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> list;
[[vk::binding(2, 0)]] StructuredBuffer<uint> fieldTiles;
[[vk::binding(3, 0)]] StructuredBuffer<uint> fieldBricks;

// trace_view (WebBXB's texel lock and reflection hits): tone mapped mid grey at 0.3, as the other views.
uint traceView() { return (params.flags >> 19) & 7u; }
bool traceHitView() { return traceView() >= 2u; }
static const float3 kTraceViewNone = float3(0.02, 0.02, 0.02);  // no ray goes from here: too rough
// A texel's own colour, from its key's hash.
float3 traceTexelColour(uint key) {
  const uint h = key * 0x9E3779B1u;
  return (float3(float((h >> 8) & 255u), float((h >> 16) & 255u), float(h >> 24)) / 255.0 * 0.7 + 0.3) * 0.3;
}

// After the glass's list (params.giPad): reflect_rough's camera of each of the last kLobeRing
// frames (texelgi.slang reflectResolveMain), 4 words each; then the reflections' work list
// (texelsun.slang pickMain): [0] the texels that fire a ray this frame, from 12 on; [1] those that
// reflect but don't (texel_quality's turns), from the list's end back; [4..6] the rays' dispatch,
// [8..10] both's. A thread a ray, warps full: most listed texels are too rough to reflect.
static const uint kLobeRing = 1024u;
static const uint kGlassListMost = 65536;  // render/texel_cache.h kGlassMost
uint lobeRingAt() { return params.giPad + 8u + 5u * kGlassListMost; }
uint reflectWorkAt() { return lobeRingAt() + 4u * kLobeRing; }
uint reflectWorkEnd() { return reflectWorkAt() + 12u + params.mask; }  // its last item

// The kept reflection, RGB9E5 (the shared-exponent format, D3D's rule).
uint lobeKeptBits(float3 c) {
  c = clamp(c, float3(0.0, 0.0, 0.0), float3(65408.0, 65408.0, 65408.0));
  const float m = max(max(c.r, c.g), max(c.b, 1e-30));
  int e = max(-16, int(floor(log2(m)))) + 16;
  float denom = exp2(float(e - 24));
  if (floor(m / denom + 0.5) >= 512.0) denom *= 2.0, ++e;
  const uint3 q = uint3(min(floor(c / denom + 0.5), float3(511.0, 511.0, 511.0)));
  return q.r | (q.g << 9) | (q.b << 18) | (uint(e) << 27);
}
float3 lobeKeptValue(uint w) {
  return float3(float(w & 511u), float((w >> 9) & 511u), float((w >> 18) & 511u)) * exp2(float(int(w >> 27) - 24));
}

// What a texel's reflection's rays hit (texelslot.slang texelLobeHitAt): bits 0-9 how far this
// frame's ray went (lobeFarOf), 10 whether it met something that moves (a rig); then the history's:
// 11-20 its rays' mean, 21-25 the frames' spread round it (octaves, its root), 26 this frame's ray
// stopped at a glass's solid texel (texelgi.slang lobeStale), 27-31 the share of the history's that
// met something that moves.
static const float kLobeFarSky = 512.0;  // metres: a ray out of the field
float lobeFarOf(float metres) { return clamp(log2(max(metres, 1e-6)), -4.0, 9.0); }  // octaves
uint lobeFarBits(float far) { return uint(round(saturate((far + 4.0) / 13.0) * 1023.0)); }
float lobeFarValue(uint w) { return float(w & 1023u) / 1023.0 * 13.0 - 4.0; }

float snormOf(uint v) { return float(int(v << 24) >> 24) / 127.0; }
