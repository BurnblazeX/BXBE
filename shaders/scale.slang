#pragma once

// --- The world scale (engine/world/scale.h), as specialization constants ---
//
// Every pipeline gets them (render/scale_spec.h): the defaults are BoxBlade's,
// a 1.5 m block, a Grid of 3, 24 texels a block.
[vk::constant_id(0)] const float kBlockMetres = 1.5;
[vk::constant_id(1)] const float kTexels = 24.0;          // the art's texels a block
[vk::constant_id(2)] const int kGridCells = 3;            // Grid cells along a block
[vk::constant_id(3)] const float kTexelMetres = 0.0625;   // a texel's side
[vk::constant_id(4)] const float kGridMetres = 0.5;       // a Grid cell's side
[vk::constant_id(5)] const float kPixelsPerMetre = 16.0;  // sprite pixels a metre
[vk::constant_id(6)] const int kTexelCount = 24;         // kTexels as an integer
// The field (render/field.h FieldLayout): voxels a tile, a brick's side in
// voxels, bricks along a tile, u32s of a tile's brick mask.
[vk::constant_id(7)] const int kFieldVoxels = 24;
[vk::constant_id(8)] const int kFieldBrick = 8;
[vk::constant_id(9)] const int kFieldBricks = 3;
[vk::constant_id(10)] const int kFieldWords = 1;
// The sun marched through the field at each texel (Tier B's `fieldsun`); off, the box light's.
[vk::constant_id(11)] const bool kFieldSun = false;
// Tier B's texel quality (cvar `texel_quality`): high 1, medium 2, low 3. The
// texel cache's opaque terrain and glass keys are blocks of at least that many
// texels a side (terrain.slang terrainKeyLevel), so every effect worked out per
// cached texel (sun, sky, lights, GI's read, reflections, mirrors, glass's
// trace) runs a block at a time; the art stays each pixel's.
[vk::constant_id(12)] const int kTexelQuality = 1;

// A key's block side in texels at its level (the face code's bits 5-6): level
// 0 is always a texel (cut-outs, models); medium and high go 1, 2, 4, 8, low
// 1, 3, 6, 12 (each divides a block's 24).
uint keySide(uint level) {
  return kTexelQuality == 3 && level > 0u ? 3u << (level - 1u) : 1u << level;
}
// Whether n is in its turn of every texel_quality frames (medium 2, low 3; high
// always): the rays thinned over the frames (texelgi.slang reflectMain, glassMain).
bool qualityTurn(uint n) {
  return kTexelQuality == 3 ? n % 3u == 0u : (kTexelQuality == 2 ? (n & 1u) == 0u : true);
}
// Frames a glass texel's lights and traced view are good for (texellamp.slang glassLampMain, texelgi.slang
// glassMain leave the frame's tag with them): past the longest gap between its
// turns (texel_quality's, light_hz's); older, nothing lights them any more and each pixel works its own out.
static const uint kGlassKept = 128u;
// The least level opaque terrain and glass are keyed at.
uint keyLevelMin() { return kTexelQuality > 1 ? 1u : 0u; }
