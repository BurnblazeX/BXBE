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
