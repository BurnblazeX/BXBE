// --- The box light's walks (A00//09): Tier C's sun and sky per light cell ---
//
// render/boxlight.h has the why and the CPU reference these mirror (boxRay,
// boxSky, boxSun), line for line but in float. Two kernels over the surface
// cells:
//   sky   the 13 sky walks: the cell's openness into a buffer. When the world changes.
//   sun   the walk to the sun, and the cell's texel: r the sun, g the sky,
//         b 1 - "a surface cell", so a filtered read can drop the rest.
//         When the sun moves (or the world changes).
// The texel goes in its block's brick, and in the border of each neighbour's
// brick it lies against, so a filtered read stays in one brick. A walk
// crosses a block with no solid cell in one step (boxRaySkipping).
// Glass lets light through untinted until its textures are in.

struct Params {
  int4 dims;   // the region in cells; w the top (local y over the highest solid cell)
  int4 size;   // the region in blocks; w how many surface cells
  float4 sun;  // xyz toward the sun, w the sky's reach in cells
  int4 grid;   // cells a block, bricks along the texture's x and y, u32s of a block's mask
};
[[vk::push_constant]] ConstantBuffer<Params> params;

[[vk::binding(0, 0)]] StructuredBuffer<uint> blocks;  // per block: its solid cells, grid.w u32s
[[vk::binding(1, 0)]] StructuredBuffer<uint> cells;   // x | y << 10 | z << 20
[[vk::binding(2, 0)]] RWStructuredBuffer<float> sky;
[[vk::binding(3, 0)]] [[vk::image_format("rgba8")]] RWTexture3D<float4> lit;
[[vk::binding(4, 0)]] StructuredBuffer<uint> bricks;  // per block: its brick, or none
[[vk::binding(5, 0)]] StructuredBuffer<uint> solidBlocks;  // a bit a block: any solid cell

static const int kSkyRays = 13;
static const uint kNoBrick = 0xFFFFFFFFu;
// render/boxlight.cpp skyDir: straight up, six at 60 degrees, six at 30 between them.
static const float3 kSkyDirs[13] = {
  float3(0, 1, 0),
  float3(0.5, 0.8660254, 0), float3(0.25, 0.8660254, 0.4330127), float3(-0.25, 0.8660254, 0.4330127),
  float3(-0.5, 0.8660254, 0), float3(-0.25, 0.8660254, -0.4330127), float3(0.25, 0.8660254, -0.4330127),
  float3(0.75, 0.5, 0.4330127), float3(0, 0.5, 0.8660254), float3(-0.75, 0.5, 0.4330127),
  float3(-0.75, 0.5, -0.4330127), float3(0, 0.5, -0.8660254), float3(0.75, 0.5, -0.4330127)
};

int3 cellAt(uint v) { return int3(int(v & 1023u), int((v >> 10) & 1023u), int(v >> 20)); }

int blockIndex(int3 b) { return (b.z * params.size.y + b.y) * params.size.x + b.x; }

// Cell c, inside the region: solid?
bool solidAt(int3 c) {
  const int n = params.grid.x;
  const int3 b = c / n;
  const int3 l = c - b * n;
  const uint bit = uint(l.x + n * (l.y + n * l.z));
  const uint at = uint(blockIndex(b) * params.grid.w) + (bit >> 5);
  return ((blocks[at] >> (bit & 31u)) & 1u) != 0u;
}

// Cell c's texel, into every brick that holds it: its block's, and the
// neighbours' whose border it is (at the block's first cell along an axis,
// the brick before's last border texel; at its last, the next one's first).
void store(int3 c, float4 v) {
  const int n = params.grid.x;
  const int3 b = c / n;
  const int3 l = c - b * n;
  const int3 other = int3(l.x == 0 ? -1 : (l.x == n - 1 ? 1 : 0), l.y == 0 ? -1 : (l.y == n - 1 ? 1 : 0),
                          l.z == 0 ? -1 : (l.z == n - 1 ? 1 : 0));
  for (int k = 0; k < 8; ++k) {
    const int3 pick = int3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    if ((pick.x == 1 && other.x == 0) || (pick.y == 1 && other.y == 0) || (pick.z == 1 && other.z == 0)) continue;
    const int3 to = b + pick * other;
    if (to.x < 0 || to.y < 0 || to.z < 0 || to.x >= params.size.x || to.y >= params.size.y || to.z >= params.size.z) continue;
    const uint brick = bricks[blockIndex(to)];
    if (brick == kNoBrick) continue;
    const uint X = uint(params.grid.y), Y = uint(params.grid.z);
    const int3 origin = int3(uint3(brick % X, (brick / X) % Y, brick / (X * Y))) * (n + 2);
    lit[uint3(origin + l + 1 - pick * other * n)] = v;
  }
}

int stepOf(float v) { return v > 0.0 ? 1 : (v < 0.0 ? -1 : 0); }
float deltaOf(float v) { return abs(v) > 1e-6 ? 1.0 / abs(v) : 1e30; }

// The walk from cell c's centre along dir: 1 if it gets out, 0 at anything
// solid. In a block with no solid cell it jumps to where the ray leaves it:
// the first cell past the face it leaves by, the other axes' cells where the
// ray is then (cell boundaries along an axis are crossed at td/2 + k td).
float walk(int3 c, float3 dir, float maxT) {
  int3 p = c;
  const int3 s = int3(stepOf(dir.x), stepOf(dir.y), stepOf(dir.z));
  const float3 td = float3(deltaOf(dir.x), deltaOf(dir.y), deltaOf(dir.z));
  float3 tm = td * 0.5;
  const int3 d = params.dims.xyz;
  const int n = params.grid.x;
  const int steps = d.x + d.y + d.z + 3;
  for (int i = 0; i < steps; ++i) {
    float t;
    const int3 b = p / n;
    const uint block = uint(blockIndex(b));
    if (((solidBlocks[block >> 5] >> (block & 31u)) & 1u) == 0u) {
      const float3 face = float3(select(s > 0, b * n + n, b * n)) - 0.5;
      const float3 exits = float3(s.x != 0 ? abs(face.x - float(c.x)) * td.x : 1e30,
                                  s.y != 0 ? abs(face.y - float(c.y)) * td.y : 1e30,
                                  s.z != 0 ? abs(face.z - float(c.z)) * td.z : 1e30);
      const int m = exits.x <= exits.y && exits.x <= exits.z ? 0 : (exits.y <= exits.z ? 1 : 2);
      t = exits[m];
      for (int a = 0; a < 3; ++a) {
        if (s[a] == 0) continue;
        if (a == m) {
          p[a] = s[a] > 0 ? b[a] * n + n : b[a] * n - 1;
        } else {
          const int k = t > td[a] * 0.5 ? int(ceil((t - td[a] * 0.5) / td[a])) : 0;
          p[a] = clamp(c[a] + s[a] * k, b[a] * n, b[a] * n + n - 1);
        }
        tm[a] = td[a] * 0.5 + float(abs(p[a] - c[a])) * td[a];
      }
    } else if (tm.x <= tm.y && tm.x <= tm.z) {
      t = tm.x; p.x += s.x; tm.x += td.x;
    } else if (tm.y <= tm.z) {
      t = tm.y; p.y += s.y; tm.y += td.y;
    } else {
      t = tm.z; p.z += s.z; tm.z += td.z;
    }
    if (t >= maxT || p.y >= params.dims.w) break;
    if (p.x < 0 || p.y < 0 || p.z < 0 || p.x >= d.x || p.y >= d.y || p.z >= d.z) break;
    if (solidAt(p)) return 0.0;
  }
  return 1.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void skyMain(uint3 id: SV_DispatchThreadID) {
  if (int(id.x) >= params.size.w) return;
  const int3 c = cellAt(cells[id.x]);
  float sum = 0.0;
  for (int k = 0; k < kSkyRays; ++k) sum += walk(c, kSkyDirs[k], params.sun.w);
  sky[id.x] = sum / float(kSkyRays);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sunMain(uint3 id: SV_DispatchThreadID) {
  if (int(id.x) >= params.size.w) return;
  const int3 c = cellAt(cells[id.x]);
  const float sun = params.sun.y > 0.0 ? walk(c, params.sun.xyz, 1e30) : 0.0;
  store(c, float4(sun, sky[id.x], 1.0, 0.0));
}
