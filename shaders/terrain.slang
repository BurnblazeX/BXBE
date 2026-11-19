// --- The terrain: Tier C's draw of the blocks ---
//
// Each face shows its material's art at the texel (render/textures.h), white
// where there's none. The light is WebBXB's basic material with its box
// light (render/boxlight.h, shaders/boxlight.slang, lightread.slang):
//   ambient  the ambient's light, darkened by the voxel AO and by the sky the
//            cells in front of the face see (skyFloor where they see none)
//   sun      the sun's light x N.L, times the cells' sun: 0 in their shadow
// both irradiance / pi, as three.js counts them, on the art's colour. With
// the box light off, the sun is unshadowed and the sky open.
//
// The voxel AO, on the Grid (WebBXB core/voxelao.js did it a block at a
// time): each face carries the openness of every Grid cell corner across it
// (render/terrain_mesh.h FaceAO), and the texel blends the four of the Grid
// square it's in, at its centre, so the shading falls in whole texels like
// everything else. The box light is read
// at the texel's centre too, filtered over the light cells round it.
//
// Three fragment entries: fsOpaque for opaque art, fsMain for cut-out art (a
// texel under half alpha is discarded), fsBlend for translucent art (its alpha
// blended).
//
// Sprites shadow the sun through cards (render/terrain.h): each card -
// upright at the sprite's feet, facing the sun, its frame as the sun sees it -
// blocks the sun where a ray toward it meets a solid pixel. It's tested at
// the light cells' centres in a compute pass (boxlight.slang cardMain) and
// laid into the box light's sun, so the read here filters it like the
// blocks' shadows: it steps and softens as they do, for no work a pixel.
//
// Sprites shadow the lights the same way (WebBXB gpu/cards.js): for each
// light reaching the face, each card turned to face THAT light, showing the
// row it sees, between the face and the light (a sprite past a light casts
// nothing toward it). Bob's own card shadows his own torch: it's held clear of
// it, ahead and to his right. The lights' read is the brightest that reached
// through the blocks; a card takes out its light's share of it.
//
// Interiors (interiorcommon.slang): a lifted block shrinks into its cell's
// centre, then collapses; only the clip position moves, so it's lit as it
// was. Faces a lifted block hid (revealed, look bit 15) take the room's
// ambient. Outside the building darkens.

#include "scale.slang"
#include "lightread.slang"
#include "interiorcommon.slang"
// The room meter (boxlight.slang roomEase): words 4-6 the room's mean light.
[[vk::binding(8, 0)]] StructuredBuffer<uint> roomMeter;

struct Params {
  float4 row0, row1, row2, row3;  // the view-projection, by row
  float4 sun;                     // xyz toward the sun, w its light
  float4 light;                   // x the ambient's light, y the sky floor, z 1 with the box light on,
                                  // w how dark outside the building goes (interiors)
  float4 debug;                   // x the parts of the shading left out (kSkip*), yzw the lift mask's origin
};
[[vk::push_constant]] ConstantBuffer<Params> params;

// The art: 24 x 24 layers, sRGB (read linear), rows top-down as the PNGs have them.
[[vk::binding(3, 0)]] Texture2DArray<float4> art;

static const float kPi = 3.14159265;
static const float kAOMin = 0.45;            // the most enclosed corner
static const float kAmbientDiffuse = 0.95;   // of three's ambient, what reaches the diffuse layer

#include "cardshadow.slang"

struct VertexIn {
  [[vk::location(0)]] float3 pos : POSITION;
  [[vk::location(1)]] float2 ab : TEXCOORD0;
  [[vk::location(2)]] uint packed : TEXCOORD1;
  [[vk::location(3)]] uint look : TEXCOORD2;
  [[vk::location(4)]] uint4 ao : TEXCOORD3;
};

struct VertexOut {
  float4 position : SV_Position;
  float2 ab : TEXCOORD0;
  nointerpolation uint packed : TEXCOORD1;
  float3 world : TEXCOORD2;
  nointerpolation uint look : TEXCOORD3;
  nointerpolation uint4 ao : TEXCOORD4;
};

// A Grid corner's openness, 0..1 (render/terrain_mesh.h aoCorner).
float aoCorner(uint4 ao, int i, int j) {
  const int k = i + (kGridCells + 1) * j;
  return float((ao[k >> 4] >> uint(2 * (k & 15))) & 3u) / 3.0;
}

[shader("vertex")]
VertexOut vsMain(VertexIn in) {
  // The block this vertex is on: a step in from the face, toward its middle.
  const uint d = (in.look >> 12) & 7u;
  const float s = (d & 1u) != 0u ? -1.0 : 1.0;
  const float3 n = d < 2u ? float3(s, 0, 0) : (d < 4u ? float3(0, s, 0) : float3(0, 0, s));
  const float3 t1 = d < 2u ? float3(0, 1, 0) : float3(1, 0, 0);
  const float3 t2 = d < 4u ? float3(0, 0, 1) : float3(0, 1, 0);
  const float3 inward = in.pos - n * 0.02 + (t1 * (0.5 - in.ab.x) + t2 * (0.5 - in.ab.y)) * 0.02;
  const int3 cell = int3(floor(inward / kBlockMetres + 0.5));
  // Lifted, it shrinks into the cell's centre, and at the end collapses.
  const float lifted = liftAt(cell, params.debug.yzw);
  const float3 centre = float3(cell) * kBlockMetres;
  // A face a lifted block hid shows only while the block across it is lifted
  // (WebBXB occlusionRevealTSL); otherwise it collapses, drawing nothing.
  const bool hidden = (in.look & 0x8000u) != 0u && liftAt(cell + int3(n), params.debug.yzw) <= 0.0;
  const float4 p = float4(lifted >= 0.999 || hidden ? centre : centre + (in.pos - centre) * (1.0 - lifted), 1.0);
  VertexOut out;
  out.position = float4(dot(params.row0, p), dot(params.row1, p), dot(params.row2, p), dot(params.row3, p));
  out.ab = in.ab;
  out.packed = in.packed;
  out.ao = in.ao;
  out.world = in.pos;
  out.look = in.look;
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

// The art's pixel (column, row from the top) for texel t of face d, laid out
// as WebBXB's blockFaceTSL lays it: sides upright, seen from outside; a top's
// first row to the north (-z). t: the texel along the face's tangent axes
// (terrain_mesh.h: x faces y then z, y faces x then z, z faces x then y).
int2 artPixel(int2 t, uint d) {
  const int last = kTexelCount - 1;
  switch (d) {
    case 0: return int2(last - t.y, last - t.x);  // +x
    case 1: return int2(t.y, last - t.x);         // -x
    case 2: return int2(t.x, t.y);                // +y
    case 3: return int2(t.x, last - t.y);         // -y
    case 4: return int2(t.x, last - t.y);         // +z
    default: return int2(last - t.x, last - t.y); // -z
  }
}

// The face lit: its art's colour (alpha in a) under the light.
// Parts of the shading left out, for profiling (terrain_skip): each alone
// shows what it costs in gpuprofile.
static const uint kSkipSpriteShadow = 1;  // the cards' tests (spriteSunCells, lampCards)
static const uint kSkipTint = 2;          // the sun's colour through glass
static const uint kSkipBoxLight = 4;      // the box light's reads
static const uint kSkipArt = 8;           // the texture read
static const uint kSkipLampCards = 16;    // the cards' tests against the lights only (lampCards)
static const uint kSkipEdges = 32;        // the sun's shadow edges sharpened (lightread.slang sharpenSun)

float4 shade(VertexOut in) {
  const uint skip = uint(params.debug.x);
  // A face a lifted block hid (the cut): its texture in the room's mean light, by form (top 1, side 0.8, bottom 0.6).
  if ((in.look & 0x8000u) != 0u) {
    const int2 tx = int2(floor(clamp(in.ab, 0.0, 0.99999) * kTexels));
    const uint dd = (in.look >> 12) & 7u;
    const float4 a = art.Load(int4(artPixel(tx, dd), int(in.look & 0xFFFu), 0));
    const float form = dd == 2u ? 1.0 : (dd == 3u ? 0.6 : 0.8);
    const float3 roomLight = float3(asfloat(roomMeter[4]), asfloat(roomMeter[5]), asfloat(roomMeter[6]));
    return float4(a.rgb * roomLight * form / kPi, a.a);
  }
  const float3 n = normalize(float3(snorm8(in.packed), snorm8(in.packed >> 8), snorm8(in.packed >> 16)));
  const int2 texel = int2(floor(clamp(in.ab, 0.0, 0.99999) * kTexels));
  const float4 albedo = (skip & kSkipArt) != 0 ? float4(0.8, 0.8, 0.8, 1.0)
                                                 : art.Load(int4(artPixel(texel, (in.look >> 12) & 7u), int(in.look & 0xFFFu), 0));
  // The Grid square this texel's centre is in, its corners' openness, and the blend there.
  const float2 q = (float2(texel) + 0.5) / kTexels * float(kGridCells);
  // Per component: a vector of spec constants would be an invalid OpConstantComposite.
  const int top = kGridCells - 1;
  const int2 sq = int2(min(int(floor(q.x)), top), min(int(floor(q.y)), top));
  const float2 t = q - float2(sq);
  const float c00 = aoCorner(in.ao, sq.x, sq.y), c10 = aoCorner(in.ao, sq.x + 1, sq.y);
  const float c01 = aoCorner(in.ao, sq.x, sq.y + 1), c11 = aoCorner(in.ao, sq.x + 1, sq.y + 1);
  const float open = lerp(lerp(c00, c10, t.x), lerp(c01, c11, t.x), t.y);
  const float ao = kAOMin + (1.0 - kAOMin) * open;
  const float contact = cards[0].x > 0.5 ? spriteContact(texelCentre(in.world, n)) : 1.0;  // under a sprite

  BoxLit lit;
  lit.sun = float3(1.0, 1.0, 1.0);
  lit.sky = 1.0;
  lit.lamp = float3(0.0, 0.0, 0.0);
  if (params.light.z > 0.5 && (skip & kSkipBoxLight) == 0) lit = boxLitAt(texelCentre(in.world, n), n, (skip & kSkipTint) == 0, (skip & kSkipEdges) == 0);
  const float ambient = params.light.x * ao * kAmbientDiffuse * lerp(params.light.y, 1.0, lit.sky);
  float3 sun = params.sun.w * lit.sun * max(dot(n, params.sun.xyz), 0.0);
  if (any(lit.lamp > 0.0) && cards[0].x > 0.5 && (skip & (kSkipSpriteShadow | kSkipLampCards)) == 0) {
    lit.lamp *= lampCards(texelCentre(in.world, n), n);
  }
  return float4(albedo.rgb * (ambient + sun + lit.lamp * ao) * contact / kPi, albedo.a);
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  const float4 c = shade(in);
  if (c.a < 0.5) discard;
  return float4(c.rgb * outsideShade(in.world, params.debug.yzw, params.light.w), 1.0);
}

// Opaque art: no discard, so the GPU can drop hidden fragments early (a
// phone's tile GPU stops doing that for a whole pipeline that discards).
[shader("fragment")]
float4 fsOpaque(VertexOut in) : SV_Target {
  return float4(shade(in).rgb * outsideShade(in.world, params.debug.yzw, params.light.w), 1.0);
}

[shader("fragment")]
float4 fsBlend(VertexOut in) : SV_Target {
  const float4 c = shade(in);
  return float4(c.rgb * outsideShade(in.world, params.debug.yzw, params.light.w), c.a);
}
