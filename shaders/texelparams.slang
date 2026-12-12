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
  uint frame;    // a count of frames: whose slice it is
  uint epoch;    // the sun store's (15 bits): what the stored sun depends on changed when it moved on
  uint mask;     // the table's slots less one
  uint skyAt;    // where the slots' sky words start (12 x slots)
  uint slices;   // the sun's slices (low 8 bits), the sky's (next 8): a stale texel's sun, a texel's sky rays, a frame in so many
  uint flags;    // 1 the sky's occlusion on; 2 the field changed (the sky's histories cut short); 4 / 8 / 16 show V / the AO / the lit ground;
                 // 32 PBR on (pbr.slang); bits 6-7 pbr_view (1 the normals, 2 the specular, 3 what it adds); 256 pbr_view mirror;
                 // 512 glass_layers 2 (glassMain: a second pane refracted), 1024 glass_dispersion;
                 // bits 11-13 glass_view (1 path, 2 thickness, 3 through, 4 reflect: glassMain; 5 sun: blendMain);
                 // 16384 reflect_rough (texelgi.slang reflectMain / reflectResolveMain: the lobe's rays)
  uint tintAt;   // where the slots' glass tints start (16 x slots)
  uint fieldEpoch;  // the epoch the field was last built in (the glass's tint: its disc rays again)
  uint boxCount;   // the edits this frame (render/terrain_cache.cpp kSunEditBoxes at most)
  uint workAt;     // where in the list the sun's work list starts (the sky's after it: 8 + slots on)
  uint lampAt;   // where the slots' lamp parts start (17 x slots: texellamp.slang)
  float sunLight;  // the sun's (or moon's) luminance: skyLight's (GI's entries, texelgi.slang)
  uint giMask;     // GI's surface cache: its slots less one (gicommon.slang)
  uint giFlags;    // 1 GI on; 2 / 4 show the bounce / the entries; the second byte its slices (gi_slices)
  float giStrength;  // a gain on the bounce the texels show (gi_strength; the light that goes round stays physical)
  float giFloor;    // the sky's floor with GI on (gi_floor): a little of the ambient however shut in
  uint giPad;      // where the glass's list starts in the list (texellamp.slang glassLampMain: render/terrain.h glassAt)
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

float snormOf(uint v) { return float(int(v << 24) >> 24) / 127.0; }
