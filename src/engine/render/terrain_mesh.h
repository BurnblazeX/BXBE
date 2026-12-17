#pragma once

// --- The terrain mesh: the world's blocks as triangles (Tier C's draw) ---
//
// Built on the CPU from the chunk store, a chunk at a time. Every drawn box
// (faces.h drawnBoxes) gives a quad per face that isn't buried; a slope is
// drawn as its plane over its span (a ramp, its two side triangles, its
// uphill side and its floor), never its baked steps.
//
// Each vertex carries what the fragment needs for the voxel AO, on the Grid
// (WebBXB core/voxelao.js did it a block at a time): the openness of every
// Grid cell corner across the block's face, flat, read from the Grid cells
// in front of the face's own plane (a slab's top sees the cells over the
// slab), and where on the block's face the vertex sits (a, b, 0..1 along the
// face's two tangent axes), so the fragment blends the four corners of the
// Grid square its texel is in. A slope's plane takes its AO as a top face at
// the slope's top.
//
// And what the fragment needs for the art (render/textures.h): the face's
// texture layer and which way it faces (d, faces.h's numbering; a slope's
// plane is a top), which orients its texels as WebBXB's blockFaceTSL does.
// Faces of translucent art go in their own index list, with each face's
// centre, to be drawn after everything solid, back to front; their glass
// texels only (look bit 16, kGlassLook). A translucent face whose layer has
// solid texels (textures.h kSolidAlpha: a stained window's frame) is drawn
// again with the cut-outs (glassCutIndices), its solid texels only, so they
// are keyed, cached and lit as any solid texel.
//
// Positions are world metres: block (x, y, z) is centred on (x, y, z) x 1.5 m.
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "engine/world/world.h"

namespace bxbe {
struct TerrainArt;
}

namespace bxbe {

struct TerrainVertex {
  float pos[3];
  float ab[2];      // along the face's tangent axes, 0..1 across the block's face
  uint32_t packed;  // normal xyz as snorm8
  uint32_t look;    // the texture layer (bits 0-11), the face d (bits 12-14), lifted (15, lift_mask.cpp), glass (16), packRect (17-31)
  uint32_t ao[4];   // the face's Grid AO (FaceAO)
};
static_assert(sizeof(TerrainVertex) == 44);

inline constexpr uint32_t kGlassLook = 1u << 16;  // a translucent material's face (terrain.slang kGlassLook)
// A face that's a whole rectangle on its block (not a slope's plane or side), for BXSS (shaders/bxss.slang):
// bit 29, its rectangle in Grid cells in bits 17-28 (a from, a to, b from, b to, three bits each). 0 for none.
inline constexpr uint32_t kBoxedLook = 1u << 29;
// ... and bits 30-31 what of it: 0 the rectangle; a slope's side, the triangle under its line, 1 rising along the
// face's level axis, 2 falling; 3 a slope's plane (bits 17-19 its rise in Grid cells, 20-21 the Facing uphill).
inline constexpr uint32_t kLookTriUp = 1u << 30, kLookTriDown = 2u << 30, kLookSlope = 3u << 30;
inline uint32_t packRect(int a0, int a1, int b0, int b1) {  // in 36ths
  const int c = gridCell36();
  if (a0 % c || a1 % c || b0 % c || b1 % c) return 0;
  return kBoxedLook | (static_cast<uint32_t>(a0 / c) << 17) | (static_cast<uint32_t>(a1 / c) << 20) |
         (static_cast<uint32_t>(b0 / c) << 23) | (static_cast<uint32_t>(b1 / c) << 26);
}
inline uint32_t packLook(int layer, int d) { return static_cast<uint32_t>(layer & 0xFFF) | (static_cast<uint32_t>(d) << 12); }

struct TerrainMesh {
  std::vector<TerrainVertex> vertices;
  std::vector<uint32_t> indices;       // opaque faces
  std::vector<uint32_t> cutIndices;    // cut-out faces (their own pipeline: a discard costs opaque ones early-Z on a phone)
  std::vector<uint32_t> blendIndices;  // translucent faces
  std::vector<uint32_t> glassCutIndices;  // translucent faces with solid texels, again: drawn as cut-outs (not the sun map's or the mirrors')
  struct BlendFace {
    float centre[3];
    uint32_t first, count;  // in blendIndices
  };
  std::vector<BlendFace> blendFaces;
  void clear() {
    vertices.clear();
    indices.clear();
    cutIndices.clear();
    blendIndices.clear();
    glassCutIndices.clear();
    blendFaces.clear();
  }
};

// The translucent faces' indices, farthest first along `forward` (the
// camera's view direction).
std::vector<uint32_t> sortedBlendIndices(const TerrainMesh& mesh, const float forward[3]);

// A face's voxel AO on the Grid: the openness (0..3 of 3 open) of its
// (G + 1)² Grid cell corners across block (x, y, z)'s face, corner (i, j) -
// i along the face's first tangent axis, j its second, from a, b = 0 - two
// bits at 2k, k = i + (G + 1) j: up to a Grid of 7. n: the face's normal,
// axis-aligned; plane36: where the face lies along it, in 36ths of the block
// (36 a whole block's + face, 0 its - face, 12 a third-high slab's top).
// The Grid cells in front of the plane are read; a cell is taken when a part
// of its tile fills it (block.h partSolidCells).
using FaceAO = std::array<uint32_t, 4>;
// The Grid cells each tile fills, kept while a chunk is meshed (keyed by tile).
using SolidCellCache = std::unordered_map<int64_t, GridCells>;
FaceAO faceGridAO(const World& world, int x, int y, int z, const std::array<int, 3>& n, int plane36,
                  SolidCellCache* cache = nullptr);
inline int aoCorner(const FaceAO& ao, int i, int j) {
  const int k = i + (kGrid + 1) * j;
  return static_cast<int>((ao[static_cast<size_t>(k / 16)] >> (2 * (k % 16))) & 3);
}

// Appends the chunk's terrain to the mesh. art: the layers and looks; null
// for none (every face white and solid).
void meshChunk(const World& world, int cx, int cz, TerrainMesh& out, const TerrainArt* art = nullptr);
// Each chunk's own mesh (as meshChunk into an empty one), on the job system.
std::vector<TerrainMesh> meshChunks(const World& world, std::span<const std::pair<int, int>> chunks,
                                    const TerrainArt* art = nullptr);
// The whole world's.
TerrainMesh meshWorld(const World& world, const TerrainArt* art = nullptr);

// Decoding a packed vertex (the shader does the same).
std::array<float, 3> vertexNormal(uint32_t packed);

}  // namespace bxbe
