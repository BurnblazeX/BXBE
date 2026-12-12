// --- The field's debug view (render/field_pass.h): what Tier B's rays see ---
//
// A ray a pixel from the camera through the field (fieldcommon.slang), over
// the scene the terrain drew:
//   1 voxels   the field alone, each voxel's face shaded by its side and
//              tinted by its tile level (a hue a level), a checker on
//              the voxels; the scene dimmed where the rays miss
//   2 overlay  the same, half over the scene: where they disagree shows
//   3 bricks   each stored brick a colour of its own, full bricks grey, a
//              dark voxel line along each brick's low edges
//   4 steps    the march's steps a pixel, blue (few) to red (128 or more)
// Magenta: a ray that started inside a solid voxel.

struct Params {
  float4 inverseViewProjection[4];  // rows
  float4 origin;                    // local voxel 0's low corner (metres), the voxel's side
  int4 tiles;                       // the region in tiles; w the mode
  int4 extent;                      // the scene's width and height, the march's steps
};

[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(0, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> scene;
[[vk::binding(1, 0)]] StructuredBuffer<uint> fieldTiles;
[[vk::binding(2, 0)]] StructuredBuffer<uint> fieldBricks;

#include "fieldcommon.slang"

float4 unproject(float2 ndc, float depth) {
  const float4 p = float4(ndc, depth, 1.0);
  return float4(dot(params.inverseViewProjection[0], p), dot(params.inverseViewProjection[1], p),
                dot(params.inverseViewProjection[2], p), dot(params.inverseViewProjection[3], p));
}

float3 hashColour(int3 c) {
  uint h = uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u;
  h ^= h >> 13;
  h *= 0x5bd1e995u;
  h ^= h >> 15;
  return float3(float(h & 255u), float((h >> 8) & 255u), float((h >> 16) & 255u)) / 255.0 * 0.7 + 0.25;
}

float3 heat(float x) {
  x = saturate(x);
  return saturate(float3(1.5 * x - 0.25, 1.0 - abs(2.0 * x - 1.0) * 1.2, 1.25 - 1.5 * x));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void viewMain(uint3 id: SV_DispatchThreadID) {
  if (id.x >= uint(params.extent.x) || id.y >= uint(params.extent.y)) return;
  const float2 ndc = (float2(id.xy) + 0.5) / float2(params.extent.xy) * 2.0 - 1.0;
  // Reversed Z: depth 1 is the near plane.
  const float4 nearH = unproject(ndc, 1.0), farH = unproject(ndc, 0.5);
  const float3 nearP = nearH.xyz / nearH.w, farP = farH.xyz / farH.w;
  const float3 d = normalize(farP - nearP);
  const float3 o = (nearP - params.origin.xyz) / params.origin.w;
  const FieldHit h = fieldMarch(o, d, 1.0e6, params.extent.z, params.tiles.xyz, 0.0, true);  // leaves: not stopped; a glass's solid texels: hits

  const float3 seen = scene[id.xy].rgb;
  const int mode = params.tiles.w;
  float3 colour;
  if (mode == 4) {
    colour = lerp(seen * 0.25, heat(float(h.steps) / 128.0), h.hit ? 1.0 : 0.6);
  } else if (!h.hit) {
    colour = mode == 2 ? seen : seen * 0.2;
  } else if (h.axis < 0) {
    colour = float3(1.0, 0.0, 1.0);
  } else {
    // The face's side: tops brightest, bottoms darkest.
    const float up = d[h.axis] > 0.0 ? -1.0 : 1.0;
    const float side = h.axis == 1 ? (up > 0.0 ? 1.0 : 0.45) : h.axis == 0 ? 0.78 : 0.62;
    float3 base = float3(0.75, 0.72, 0.66);
    if (mode == 3) {
      const int3 brick = h.voxel / kFieldBrick;
      base = h.full ? float3(0.55, 0.57, 0.6) : hashColour(brick);
      // Dark where the face meets a brick's edge.
      const int3 inBrick = h.voxel - brick * kFieldBrick;
      bool edge = false;
      [unroll] for (int a = 0; a < 3; ++a) {
        if (a != h.axis && inBrick[a] == 0) edge = true;
      }
      if (edge) base *= 0.45;
    } else {
      // Tinted by the tile level the voxel is in (a hue a level, the golden
      // angle apart), so what stands on the ground (a chair's seat) doesn't
      // melt into it seen from above.
      const float hue = frac(float(h.voxel.y / kFieldVoxels) * 0.618034) * 6.0;
      const float3 rgb = saturate(float3(abs(hue - 3.0) - 1.0, 2.0 - abs(hue - 2.0), 2.0 - abs(hue - 4.0)));
      base = lerp(float3(0.74, 0.72, 0.68), rgb, 0.3);
      if (((h.voxel.x + h.voxel.y + h.voxel.z) & 1) != 0) base *= 0.86;
    }
    colour = base * side;
    if (mode == 2) colour = lerp(seen, colour, 0.5);
  }
  scene[id.xy] = float4(colour, 1.0);
}
