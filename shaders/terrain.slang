// --- The terrain (A00//09): Tier C's draw of the blocks, the whiteworld ---
//
// Every surface white until the art is in. The light is WebBXB's basic
// material with its box light (render/boxlight.h, shaders/boxlight.slang):
//   ambient  the ambient's light, darkened by the voxel AO and by the sky the
//            boxes in front of the face see (skyFloor where they see none)
//   sun      the sun's light x N.L, times the boxes' sun: 0 in their shadow
// both irradiance / pi, as three.js counts them. With the box light off,
// the sun is unshadowed and the sky open.
//
// The voxel AO (WebBXB core/voxelao.js): each face carries its four corners'
// openness, and is blended between them at the texel - 24 a block - so the
// shading falls in whole texels like everything else. The box light is read
// at the texel's centre too, filtered over the light cells round it.

struct Params {
  float4 row0, row1, row2, row3;  // the view-projection, by row
  float4 sun;                     // xyz toward the sun, w its light
  float4 light;                   // x the ambient's light, y the sky floor, z 1 with the box light on
};
[[vk::push_constant]] ConstantBuffer<Params> params;

// The box light's grid (render/terrain.h): light cells, n a block, and the
// bricks they're kept in.
struct LightGrid {
  float4 origin;    // xyz the light cell coordinate of world 0 (minus), w cells a metre
  int4 blocks;      // xyz the region in blocks, w n
  int4 atlas;       // xyz bricks along the texture's axes, w a brick's texels a side (n + 2)
  float4 atlasInv;  // xyz one over the texture's size in texels
};
// The bricks: r the sun, g the sky, b 1 at a surface cell (0 elsewhere).
[[vk::binding(0, 0)]] Sampler3D<float4> boxLight;
[[vk::binding(1, 0)]] StructuredBuffer<uint> bricks;  // per block: its brick, or none
[[vk::binding(2, 0)]] ConstantBuffer<LightGrid> grid;

static const float kPi = 3.14159265;
static const float kTexels = 24.0;           // a block's texels
static const float kTexelMetres = 1.5 / 24.0;
static const float kAOMin = 0.45;            // the most enclosed corner
static const float kAmbientDiffuse = 0.95;   // of three's ambient, what reaches the diffuse layer

struct VertexIn {
  [[vk::location(0)]] float3 pos : POSITION;
  [[vk::location(1)]] float2 ab : TEXCOORD0;
  [[vk::location(2)]] uint packed : TEXCOORD1;
};

struct VertexOut {
  float4 position : SV_Position;
  float2 ab : TEXCOORD0;
  nointerpolation uint packed : TEXCOORD1;
  float3 world : TEXCOORD2;
};

[shader("vertex")]
VertexOut vsMain(VertexIn in) {
  const float4 p = float4(in.pos, 1.0);
  VertexOut out;
  out.position = float4(dot(params.row0, p), dot(params.row1, p), dot(params.row2, p), dot(params.row3, p));
  out.ab = in.ab;
  out.packed = in.packed;
  out.world = in.pos;
  return out;
}

float snorm8(uint v) {
  const int i = int(v & 0xFF);
  return float(i >= 128 ? i - 256 : i) / 127.0;
}

// The centre of the texel at p on a face with normal n: across the face, the
// texel's middle; along n, on the face's plane. A slope's plane (no axis
// normal) is read where it is.
float3 texelCentre(float3 p, float3 n) {
  const float3 axis = step(0.99, abs(n));
  if (axis.x + axis.y + axis.z < 0.5) return p;
  const float3 across = (floor((p - n * (kTexelMetres * 0.01)) / kTexelMetres) + 0.5) * kTexelMetres;
  const float3 onPlane = round(p / kTexelMetres) * kTexelMetres;
  return lerp(across, onPlane, axis);
}

// A world point as light cell coordinates: cell centres on whole numbers.
float3 cellAt(float3 q) { return q * grid.origin.w - grid.origin.xyz; }

// The light at cell coordinates u, filtered: from the brick of the block
// holding u, whose border has the neighbours' cells; 0 where there's none.
float4 lightAt(float3 u) {
  const int n = grid.blocks.w;
  const int3 b = int3(floor((u + 0.5) / float(n)));
  if (b.x < 0 || b.y < 0 || b.z < 0 || b.x >= grid.blocks.x || b.y >= grid.blocks.y || b.z >= grid.blocks.z) {
    return float4(0.0, 0.0, 0.0, 0.0);
  }
  const uint k = bricks[(b.z * grid.blocks.y + b.y) * grid.blocks.x + b.x];
  if (k == 0xFFFFFFFFu) return float4(0.0, 0.0, 0.0, 0.0);
  const uint X = uint(grid.atlas.x), Y = uint(grid.atlas.y);
  const float3 origin = float3(uint3(k % X, (k / X) % Y, k / (X * Y))) * float(grid.atlas.w);
  return boxLight.SampleLevel((origin + u - float3(b * n) + 1.5) * grid.atlasInv.xyz, 0.0);
}

// The sun and sky at the face (WebBXB gpu/boxlight.js boxLightAtTSL): read in
// the layer of cells in front of it, at their centres along n, and divided by
// how much of the blend was surface cells. Where none were (a slope's plane
// over a step), a cell further out. Off the region: unshadowed and open.
float2 boxLightAt(float3 p, float3 n) {
  const float cell = 1.0 / grid.origin.w;
  const float3 u = cellAt(p + n * (cell * 0.5));
  float4 a = lightAt(u);
  if (a.b < 0.01) a = lightAt(cellAt(p + n * (cell * 1.5)));
  const float3 last = float3(grid.blocks.xyz * grid.blocks.w) - 0.5;
  if (any(u < -0.5) || any(u > last)) return float2(1.0, 1.0);
  const float k = min(a.b * 100.0, 1.0) / max(a.b, 1e-3);
  return a.rg * k;
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  const float3 n = normalize(float3(snorm8(in.packed), snorm8(in.packed >> 8), snorm8(in.packed >> 16)));
  // The corners' openness, in thirds, and the blend at this texel's centre.
  const float c00 = float((in.packed >> 24) & 3) / 3.0, c10 = float((in.packed >> 26) & 3) / 3.0;
  const float c01 = float((in.packed >> 28) & 3) / 3.0, c11 = float((in.packed >> 30) & 3) / 3.0;
  const float2 t = (floor(clamp(in.ab, 0.0, 0.99999) * kTexels) + 0.5) / kTexels;
  const float open = lerp(lerp(c00, c10, t.x), lerp(c01, c11, t.x), t.y);
  const float ao = kAOMin + (1.0 - kAOMin) * open;

  const float2 lit = params.light.z > 0.5 ? boxLightAt(texelCentre(in.world, n), n) : float2(1.0, 1.0);
  const float3 albedo = float3(1.0, 1.0, 1.0);
  const float ambient = params.light.x * ao * kAmbientDiffuse * lerp(params.light.y, 1.0, lit.y);
  const float sun = params.sun.w * lit.x * max(dot(n, params.sun.xyz), 0.0);
  return float4(albedo * (ambient + sun) / kPi, 1.0);
}
