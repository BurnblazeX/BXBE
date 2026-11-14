#pragma once

// --- The terrain mesh: the world's blocks as triangles (Tier C's draw) ---
//
// Built on the CPU from the chunk store, a chunk at a time. Every drawn box
// (faces.h drawnBoxes) gives a quad per face that isn't buried; a slope is
// drawn as its plane over its span (a ramp, its two side triangles, its
// uphill side and its floor), never its baked steps.
//
// Each vertex carries what the fragment needs for the voxel AO (WebBXB
// core/voxelao.js): the face's four corner openness values, flat, and where
// on the block's face the vertex sits (a, b, 0..1 along the face's two
// tangent axes), so the fragment blends the corners bilinearly at its texel.
// A slope's plane takes its AO as a top face of its own block.
//
// Positions are world metres: block (x, y, z) is centred on (x, y, z) x 1.5 m.
#include <cstdint>
#include <vector>

#include "engine/world/world.h"

namespace bxbe {

struct TerrainVertex {
  float pos[3];
  float ab[2];      // along the face's tangent axes, 0..1 across the block's face
  uint32_t packed;  // normal xyz as snorm8, then the four corners' AO (2 bits each: 0..3 thirds open)
};
static_assert(sizeof(TerrainVertex) == 24);

struct TerrainMesh {
  std::vector<TerrainVertex> vertices;
  std::vector<uint32_t> indices;
  void clear() {
    vertices.clear();
    indices.clear();
  }
};

// The four corners' openness of a face (0..3 of 3 open): c00, c10, c01, c11,
// at (a, b) = (0, 0), (1, 0), (0, 1), (1, 1). n: the face's normal, axis-aligned.
std::array<int, 4> faceCornerAO(const World& world, int x, int y, int z, const std::array<int, 3>& n);

// Appends the chunk's terrain to the mesh.
void meshChunk(const World& world, int cx, int cz, TerrainMesh& out);
// The whole world's.
TerrainMesh meshWorld(const World& world);

// Decoding a packed vertex (the shader does the same).
std::array<float, 3> vertexNormal(uint32_t packed);
std::array<int, 4> vertexAO(uint32_t packed);

}  // namespace bxbe
