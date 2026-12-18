// --- The terrain: Tier C's draw of the blocks ---
//
// Each face shows its material's art at the texel (render/textures.h), white
// where there's none. The light is WebBXB's basic material with its box
// light (render/boxlight.h, shaders/boxlight.slang, lightread.slang):
//   ambient  the ambient's light, darkened by the voxel AO and by the sky the
//            cells in front of the face see (skyFloor where they see none)
//   sun      the sun's light x N.L, times the cells' sun: 0 in their shadow;
//            in Tier B (kFieldSun) the field's instead, marched at the texel
//            (fieldcommon.slang fieldSun), with the cards tested there too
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
// blended). A translucent material's faces (look bit 16, kGlassLook) are drawn
// twice: their solid texels (render/textures.h kSolidAlpha: a stained
// window's frame) with the cut-outs, keyed, cached and lit as any solid
// texel; their glass texels blended (cutGone, glassGone).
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
  float4 misc;                    // x seconds; y the picture's width, z where the texel table's data start
};
[[vk::push_constant]] ConstantBuffer<Params> params;

// The art: 24 x 24 layers, sRGB (read linear), rows top-down as the PNGs have them.
[[vk::binding(3, 0)]] Texture2DArray<float4> art;
// The same art with its mips (render/image_array.h), trilinear and anisotropic,
// repeating: far off, where a texel is under a pixel, the art read a texel a
// pixel shimmers (artFiltered).
[[vk::binding(26, 0)]] Sampler2DArray<float4> artFar;
// Tier B's PBR (pbr.slang): each art layer's _n at 2 x layer, its _s after (render/textures.h).
[[vk::binding(28, 0)]] Texture2DArray<float4> artMaps;

static const float kPi = 3.14159265;
static const float kAOMin = 0.45;            // the most enclosed corner
static const float kAmbientDiffuse = 0.95;   // of three's ambient, what reaches the diffuse layer

#include "cardshadow.slang"
// Tier B's field (render/field_pass.h), for the sun marched through it (kFieldSun).
[[vk::binding(14, 0)]] StructuredBuffer<uint> fieldTiles;
[[vk::binding(15, 0)]] StructuredBuffer<uint> fieldBricks;
#include "fieldcommon.slang"
#include "texelcache.slang"
#define GI_READ
#include "gicommon.slang"
#include "smokecommon.slang"
#define FIELD_LAMP_CARDS
#define FIELD_LAMP_SMOKE
#define FIELD_LAMP_PBR
#include "fieldlamp.slang"
#include "skycommon.slang"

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

static const uint kBoxedLook = 0x20000000u;  // render/terrain_mesh.h: the look's bits 17-28 its rectangle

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
  out.packed = lifted > 0.0 ? in.packed | 0x1000000u : in.packed;  // over the normal: shrinking (bxssCode)
  out.ao = in.ao;
  out.world = in.pos;
  out.look = in.look;
  return out;
}

// --- The sun map (render/sun_map.cpp): how far along the sun the first surface it meets is ---
// The rows its view from the sun, sun.xyz toward the sun and sun.w the base
// (under every s, so 0, the cleared value, is "nothing"). No lifting: a roof
// lifted for the camera still shadows.
struct SunMapOut {
  float4 position : SV_Position;
  float3 world : TEXCOORD0;
};

[shader("vertex")]
SunMapOut vsSunMap(VertexIn in) {
  const float4 p = float4(in.pos, 1.0);
  SunMapOut o;
  o.position = float4(dot(params.row0, p), dot(params.row1, p), dot(params.row2, p), dot(params.row3, p));
  o.world = in.pos;
  return o;
}

[shader("fragment")]
float fsSunMap(SunMapOut in) : SV_Target {
  return dot(in.world, params.sun.xyz) - params.sun.w;
}

float snorm8(uint v) {
  const int i = int(v & 0xFF);
  return float(i >= 128 ? i - 256 : i) / 127.0;
}

// The centre of the texel at p on a face with normal n: across the face, the
// texel's middle; along n, on the face's plane. A slope's plane (no axis
// normal) is read where it is.
float3 texelCentre(float3 p, float3 n, float size = kTexelMetres) {
  const float3 axis = step(0.99, abs(n));
  if (axis.x + axis.y + axis.z < 0.5) return p;
  const float3 across = (floor((p - n * (kTexelMetres * 0.01)) / size) + 0.5) * size;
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
static const uint kSkipSpriteShadow = 1;  // the cards' shadows
static const uint kSkipTint = 2;          // the sun's colour through glass
static const uint kSkipBoxLight = 4;      // the box light's reads
static const uint kSkipArt = 8;           // the texture read
static const uint kSkipLampCards = 16;    // the cards' shadows from the lights only
static const uint kSkipEdges = 32;        // the sun's shadow edges sharpened (lightread.slang sharpenSun)
static const uint kSkipFarArt = 4096;     // the art's far filtering (artFiltered)
static const uint kSkipPbr = 8192;        // PBR's maps and highlights (pbr.slang)

// Tier B's PBR on (light.z's bit 4, the `pbr` module) and not skipped; its debug view (light.z / 8: 1 the normals, 2 the specular, 3 what it adds).
bool pbrOn() { return kFieldSun && (uint(params.light.z) & 4u) != 0 && (uint(params.debug.x) & kSkipPbr) == 0; }
uint pbrView() { return (uint(params.light.z) >> 3) & 3u; }
uint glassView() { return (uint(params.light.z) >> 5) & 7u; }  // glass_view 1-4: glassMain's views (fsBlend)
// A debug view's colour (tone mapped mid grey near 0.3).
float3 pbrViewColour(Pbr p, float3 spec) {
  const uint v = pbrView();
  if (v == 1u) return (p.n * 0.5 + 0.5) * 0.3;
  if (v == 2u) return float3(dot(p.f0, float3(0.2126, 0.7152, 0.0722)), pbrAlpha(p), p.metal ? 1.0 : 0.0) * 0.3;
  return spec;
}

// --- The art far off (WebBXB gpu/terrain.js terrainAlbedoTSL) ---
// The texel's own colour while a texel covers a pixel or more, so the art
// stays crisp up close; past that, where it would shimmer, the art mipmapped
// and anisotropic, blended in from 0.75 to 1.5 texels a pixel. Only the
// colour: the light stays the texel's (Tier B: texelread.slang multiplies
// the cached texel by artFarRatio's ratio). gAbDx, gAbDy: ab's screen
// derivatives, taken where every lane runs (artFarAt); gArtFar: the forward
// draws, not the texel cache's shade pass, which shades the texel's own.
static bool gArtFar = false;
static float2 gAbDx = float2(0.0, 0.0), gAbDy = float2(0.0, 0.0);

// The art's uv for the face's ab as artPixel lays its texels out, and the same
// map's linear part for a derivative.
float2 artUv(float2 ab, uint d) {
  switch (d) {
    case 0: return float2(1.0 - ab.y, 1.0 - ab.x);
    case 1: return float2(ab.y, 1.0 - ab.x);
    case 2: return ab;
    case 3: case 4: return float2(ab.x, 1.0 - ab.y);
    default: return float2(1.0 - ab.x, 1.0 - ab.y);
  }
}
float2 artUvGrad(float2 g, uint d) {
  switch (d) {
    case 0: return float2(-g.y, -g.x);
    case 1: return float2(g.y, -g.x);
    case 2: return g;
    case 3: case 4: return float2(g.x, -g.y);
    default: return -g;
  }
}

float3 artFiltered(float3 own, float2 ab, uint look, float2 gx, float2 gy) {
  const float texels = max(length(gx), length(gy)) * kTexels;  // texels a pixel, the longer way
  const float k = smoothstep(0.75, 1.5, texels);
  if (k <= 0.0) return own;
  const uint d = (look >> 12) & 7u;
  const float3 uvw = float3(artUv(clamp(ab, 0.0, 1.0), d), float(look & 0xFFFu));
  return lerp(own, artFar.SampleGrad(uvw, artUvGrad(gx, d), artUvGrad(gy, d)).rgb, k);
}

static const uint kGlassLook = 0x10000u;       // render/terrain_mesh.h: a translucent material's face
static const float kSolidAlpha = 239.5 / 255.0;  // render/textures.h kSolidAlpha: a texel solid from here up

// The art's own alpha at this fragment's texel.
float artAlpha(VertexOut in) {
  const int2 texel = int2(floor(clamp(in.ab, 0.0, 0.99999) * kTexels));
  return art.Load(int4(artPixel(texel, (in.look >> 12) & 7u), int(in.look & 0xFFFu), 0)).a;
}
// A cut-out draw leaves out a cut-out's clear texels and a glass face's glass ones.
bool cutGone(float a, uint look) { return a < ((look & kGlassLook) != 0u ? kSolidAlpha : 0.5); }
// A glass draw leaves out a glass face's solid texels (the cut-out draw has them).
bool glassGone(float a) { return a >= kSolidAlpha; }

void artFarAt(float2 ab) {
  gAbDx = ddx(ab);
  gAbDy = ddy(ab);
  gArtFar = true;
  // For bxsslite.slang (light.z's bit 12) filtered by the picture's pixels, not this draw's: it takes a texel's light as
  // its colour over its own art.
  if ((uint(params.light.z) & 4096u) != 0u) {
    const float k = 1.0 / sqrt(float(max((uint(params.light.z) >> 8) & 15u, 1u)));
    gAbDx *= k;
    gAbDy *= k;
  }
}

// Glass (Tier B, uncached): its lights are the same at every pixel of a
// texel (taken at its centre), so the pixel that claims the nearest glass's
// texel (the glass key pass) lists it (fsShadeGlass), texellamp.slang
// glassLampMain lights it a thread a texel into its slot, and every pixel of
// it takes them (fsBlend: gGlassHave, gGlassLamp, gGlassSpec).
static bool gGlassHave = false;
static float3 gGlassLamp = float3(0.0, 0.0, 0.0);
static float3 gGlassSun = float3(0.0, 0.0, 0.0);  // the field's sun through the smoke (the cards stay a pixel's)
static float3 gGlassSpec = float3(0.0, 0.0, 0.0);
// Its view, traced (texelgi.slang glassMain: F of its reflection plus what's
// seen through it, tinted): shade then gives its highlights alone.
static bool gGlassTraced = false;

// A traced glass texel's highlights: the sun's (through the field, kept: gGlassSun) and the lights'
// (gGlassSpec), all its draw puts over the trace.
float3 glassTracedHighlights(VertexOut in) {
  const float3 n = normalize(float3(snorm8(in.packed), snorm8(in.packed >> 8), snorm8(in.packed >> 16)));
  const uint face = (in.look >> 12) & 7u;
  const int2 pixel = artPixel(int2(floor(clamp(in.ab, 0.0, 0.99999) * kTexels)), face);
  const int layer = 2 * int(in.look & 0xFFFu);
  const float3 c = texelCentre(in.world, n);
  const float contact = cards[0].x > 0.5 ? spriteContact(c) : 1.0;
  float3 hl = gGlassSpec;
  if (any(gGlassSun > 0.0) && dot(n, params.sun.xyz) > 0.0 && params.sun.w > 0.0 && params.sun.y > 0.0) {
    float3 T, B;
    pbrBoxFrame(face, n, T, B);
    const Pbr pb = pbrAt(n, T, B, artMaps.Load(int4(pixel, layer, 0)), artMaps.Load(int4(pixel, layer + 1, 0)),
                         art.Load(int4(pixel, int(in.look & 0xFFFu), 0)).rgb, normalize(sky.camera.xyz - c));
    float3 v = gGlassSun;
    if (anyCasters() && (uint(params.debug.x) & kSkipSpriteShadow) == 0)
      v *= sunCards(c, asfloat(fieldTiles[9]), asfloat(fieldTiles[11]) * asfloat(fieldTiles[3]));
    hl += skyLight(params.sun.w) * pbrSpec(pb, params.sun.xyz, sky.sunDir.w) * v;
  }
  return hl * contact;
}

float4 shade(VertexOut in) {
  const uint skip = uint(params.debug.x);
  // A key's block at texel_quality medium and low: its normal map, AO and surface are each texel's own, at the read (texelOwn).
  const bool flat = kTexelQuality > 1 && gBlock && gDeferSun;
  // A face a lifted block hid (the cut): its texture in the room's mean light, by form (top 1, side 0.8, bottom 0.6).
  if ((in.look & 0x8000u) != 0u) {
    const int2 tx = int2(floor(clamp(in.ab, 0.0, 0.99999) * kTexels));
    const uint dd = (in.look >> 12) & 7u;
    float4 a = art.Load(int4(artPixel(tx, dd), int(in.look & 0xFFFu), 0));
    if (gArtFar && (skip & kSkipFarArt) == 0) a.rgb = artFiltered(a.rgb, in.ab, in.look, gAbDx, gAbDy);
    const float form = dd == 2u ? 1.0 : (dd == 3u ? 0.6 : 0.8);
    const float3 roomLight = float3(asfloat(roomMeter[4]), asfloat(roomMeter[5]), asfloat(roomMeter[6]));
    return float4(a.rgb * roomLight * form / kPi, a.a);
  }
  const float3 n = normalize(float3(snorm8(in.packed), snorm8(in.packed >> 8), snorm8(in.packed >> 16)));
  const int2 texel = int2(floor(clamp(in.ab, 0.0, 0.99999) * kTexels));
  const uint face = (in.look >> 12) & 7u;
  const int2 pixel = artPixel(texel, face);
  float4 albedo = (skip & kSkipArt) != 0 ? float4(0.8, 0.8, 0.8, 1.0) : art.Load(int4(pixel, int(in.look & 0xFFFu), 0));
  if (gArtFar && (skip & (kSkipArt | kSkipFarArt)) == 0) albedo.rgb = artFiltered(albedo.rgb, in.ab, in.look, gAbDx, gAbDy);
  // PBR (pbr.slang): the texel's maps; the diffuse takes its share.
  Pbr pb = pbrOff(n);
  if (pbrOn()) {
    const int layer = 2 * int(in.look & 0xFFFu);
    float3 T, B;
    pbrBoxFrame(face, n, T, B);
    const float3 c = texelCentre(in.world, n);
    pb = pbrAt(n, T, B, artMaps.Load(int4(pixel, layer, 0)), artMaps.Load(int4(pixel, layer + 1, 0)), albedo.rgb,
               normalize(sky.camera.xyz - c));
    if (!flat) albedo.rgb *= pb.kd;
  }
  // The Grid square this texel's centre is in, its corners' openness, and the blend there.
  const float2 q = (float2(texel) + 0.5) / kTexels * float(kGridCells);
  // Per component: a vector of spec constants would be an invalid OpConstantComposite.
  const int top = kGridCells - 1;
  const int2 sq = int2(min(int(floor(q.x)), top), min(int(floor(q.y)), top));
  const float2 t = q - float2(sq);
  const float c00 = aoCorner(in.ao, sq.x, sq.y), c10 = aoCorner(in.ao, sq.x + 1, sq.y);
  const float c01 = aoCorner(in.ao, sq.x, sq.y + 1), c11 = aoCorner(in.ao, sq.x + 1, sq.y + 1);
  const float open = lerp(lerp(c00, c10, t.x), lerp(c01, c11, t.x), t.y);
  const float ao = (uint(params.light.z) & 2u) != 0 ? kAOMin + (1.0 - kAOMin) * open : 1.0;  // voxel AO: Tier C
  const float contact = cards[0].x > 0.5 ? spriteContact(texelCentre(in.world, n)) : 1.0;  // under a sprite
  // The sky a rig's boxes cover (rigshadow.slang): its feet's AO, the wall behind it.
  const float rigSky = cards[0].z > 0.5 && (skip & kSkipSpriteShadow) == 0 ? rigSkyOcclusion(texelCentre(in.world, n), n) : 1.0;

  BoxLit lit;
  lit.sun = float3(1.0, 1.0, 1.0);
  lit.sky = 1.0;
  lit.lamp = float3(0.0, 0.0, 0.0);
  lit.bounce = float3(0.0, 0.0, 0.0);
  if ((uint(params.light.z) & 1u) != 0 && (skip & kSkipBoxLight) == 0) lit = boxLitAt(texelCentre(in.world, n), n, (skip & kSkipTint) == 0, (skip & kSkipEdges) == 0,
                                                                                          (skip & (kSkipSpriteShadow | kSkipLampCards)) == 0);
  if (kFieldSun && !gDeferSun && clouds.head.y > 0.5) lit.sky *= smokeSky(texelCentre(in.world, n), n);  // uncached Tier B: the smoke over it
  float3 ambient = skyIrradiance(pb.n) * (ao * pb.ao * rigSky * kAmbientDiffuse * lerp(params.light.y, 1.0, lit.sky));
  ambient += lit.bounce * (ao * pb.ao * rigSky * kAmbientDiffuse);  // Tier C's (floodread.slang)
  // GI's bounce for a texel the cache has no slot for (misc.w its gain, 0 with no GI): the entries round it, read.
  float3 gE;
  float gAO;
  if (kFieldSun && !gDeferSun && params.misc.w > 0.0 && giBounceAt(texelCentre(in.world, n), n, pb.n, gE, gAO)) {
    ambient += gE * (ao * pb.ao * kAmbientDiffuse * params.misc.w);
  }
  // PBR's specular: the reflection's ambient part (the uncached draw's all; the texel cache's blend has its own) and the highlights.
  float3 spec = float3(0.0, 0.0, 0.0);
  if (pb.on && !gDeferSun) {
    const float3 r = pbrReflect(pb, n);
    float3 env = skyIrradiance(r) * lerp(params.light.y, 1.0, lit.sky);
    if (kFieldSun && params.misc.w > 0.0 && giBounceAt(texelCentre(in.world, n), n, n, gE, gAO)) env += gE * params.misc.w;
    spec = pb.F * env * (ao / kPi);
  }
  float3 sun = skyLight(params.sun.w) * lit.sun * max(dot(n, params.sun.xyz), 0.0);
  if (kFieldSun) {
    const float nl = max(dot(n, params.sun.xyz), 0.0);
    sun = float3(0.0, 0.0, 0.0);
    if (nl > 0.0 && params.sun.w > 0.0 && params.sun.y > 0.0) {
      const float3 at = texelCentre(in.world, n);
      float3 v = gDeferSun ? float3(1.0, 1.0, 1.0) : gGlassHave ? gGlassSun : fieldSun(at, n, params.sun.xyz) * smokeSun(at, params.sun.xyz);  // deferred: texelsun.slang marches it
      // (a key's block: at each of its texels, shadeTexel's blockCards)
      if (!flat && any(v > 0.0) && anyCasters() && (skip & kSkipSpriteShadow) == 0) v *= sunCards(at, asfloat(fieldTiles[9]), asfloat(fieldTiles[11]) * asfloat(fieldTiles[3]));
      // PBR: the bumped normal's N.L, and the highlight (the texel cache's apart, unshadowed: the blend shadows it).
      sun = v * skyLight(params.sun.w * (flat ? 1.0 : pb.on ? max(dot(pb.n, params.sun.xyz), 0.0) : nl));
      if (pb.on) {
        const float3 hl = skyLight(params.sun.w) * pbrSpec(pb, params.sun.xyz, sky.sunDir.w);
        if (gDeferSun) gSunSpec = hl * contact;
        else spec += hl * v;
      }
    }
  }
  if (kFieldSun && (gDeferSun || fieldLampList[0].x > 0.5) && (skip & kSkipBoxLight) == 0) {
    // Tier B's lights through the field (fieldlamp.slang), with the cards;
    // the texel cache's after (texellamp.slang).
    const bool lampCards = anyCasters() && (skip & (kSkipSpriteShadow | kSkipLampCards)) == 0;
    if (gDeferSun) {
      gLampPart = albedo.rgb * ao * contact / kPi;
      gLampCards = lampCards;
    } else {
      gLampPbr = pb;
      gLampDisc = false;  // drawn every frame, not kept: the centre ray's glass and leaves (fieldlamp.slang)
      if (gGlassHave) {
        lit.lamp = gGlassLamp;
        gLampSpec = gGlassSpec;
      } else {
        lit.lamp = fieldLampsAt(texelCentre(in.world, n), n, lampCards);
      }
      spec += gLampSpec * ao;
      gLampPbr = pbrOff(n);
    }
  }
  if (gDeferSun && kFieldSun) {
    // The texel cache: the sun's shadow and the sky's occlusion come after (texelsun.slang).
    gSunPart = albedo.rgb * sun * contact / kPi;
    gSkyPart = albedo.rgb * (ao * (flat ? 1.0 : pb.ao) * rigSky * kAmbientDiffuse) * contact / kPi;
    gPbr = pb;
    sun = float3(0.0, 0.0, 0.0);
    ambient = float3(0.0, 0.0, 0.0);
  }
  if (pb.on && pbrView() != 0u && !gDeferSun) return float4(pbrViewColour(pb, spec * contact), albedo.a);
  return float4(albedo.rgb * (ambient + sun + lit.lamp * ao) * contact / kPi + spec * contact, albedo.a);
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  artFarAt(in.ab);
  const float4 c = shade(in);
  if (cutGone(c.a, in.look)) discard;
  return float4(skyAerial(c.rgb * outsideShade(in.world, params.debug.yzw, params.light.w), in.world), 1.0);
}

// --- The texel cache (Tier B, texelcache.slang: the visible-texel table) ---
// Far off, a key is a block of texels, not one (opaque terrain only, gCoarse:
// the key and shade passes of the opaque faces): 2^level a side, the level the
// least that gives it kKeyPixels pixels (1 with a slot a pixel, misc.y bit 23:
// blocks 1-2 pixels wide; else 4, 2-4 wide). Past a texel a pixel each pixel was
// its own key, and a view over a city asked for more than the table's slots
// (a slot for two pixels): its pixels went without (the sky through them) and
// the table took the old view's 600 frames to make room. The art stays each
// pixel's own (artFarRatio over the block's centre's texel, the one shaded):
// only the light is shared. The level rides in the key's face code (bits 5-6).
static bool gCoarse = false;
static const uint kKeyLevels = 3u;
// texel_quality medium and low (scale.slang kTexelQuality) key opaque terrain and
// glass a level up at least: blocks of 2 or 3 texels a side.
static bool gBlock = false;
uint terrainKeyLevel(VertexOut in) {
  const uint least = gBlock ? keyLevelMin() : 0u;
  if (!gCoarse || (uint(params.debug.x) & 262144u) != 0u) return least;  // terrain_skip 262144: no far blocks
  const float keyPixels = (uint(params.misc.y) & 0x800000u) != 0u ? 1.0 : 4.0;
  const float area = length(cross(ddx(in.world), ddy(in.world)));  // a pixel's footprint on the face, m^2
  // pixels a texel: the picture's, where it's drawn small for BXSS (light.z's bits 8-11, the picture's pixels a drawn one)
  const float perTexel = kTexelMetres * kTexelMetres * float(max((uint(params.light.z) >> 8) & 15u, 1u)) / max(area, 1e-12);
  // The least level whose block has keyPixels pixels.
  uint level = least;
  [unroll] for (uint l = 1u; l <= kKeyLevels; ++l) {
    const float side = float(keySide(l - 1u));
    if (l > level && side * side * perTexel < keyPixels) level = l;
  }
  return level;
}

// The texel's centre on its face (its block's, level): an axis face's from
// texelCentre; a slope's plane, from where this pixel is on it, through the
// derivatives of world and ab (exact on a plane).
float3 terrainTexelCentre(VertexOut in, float3 n, uint level) {
  const float3 px = ddx(in.world), py = ddy(in.world);
  const float2 ax = ddx(in.ab), ay = ddy(in.ab);
  const float3 an = abs(n);
  if (max(an.x, max(an.y, an.z)) >= 0.99) return texelCentre(in.world, n, kTexelMetres * float(keySide(level)));
  const float det = ax.x * ay.y - ax.y * ay.x;
  if (abs(det) < 1e-12) return in.world;
  const float cells = kTexels / float(keySide(level));
  const float2 d = (floor(clamp(in.ab, 0.0, 0.99999) * cells) + 0.5) / cells - in.ab;
  return in.world + px * ((d.x * ay.y - d.y * ay.x) / det) + py * ((ax.x * d.y - ax.y * d.x) / det);
}

// The face's ab at c, a point on its plane: through the derivatives of world
// and ab (exact on a plane). The shade pass takes the art at the texel's
// centre this way, not at the claiming pixel, which sits at the texel's edge
// and could round into the next art texel (texels flickering as the view moved).
float2 terrainAbAt(VertexOut in, float3 c) {
  const float3 px = ddx(in.world), py = ddy(in.world);
  const float2 ax = ddx(in.ab), ay = ddy(in.ab);
  const float3 d = c - in.world;
  const float a11 = dot(px, px), a12 = dot(px, py), a22 = dot(py, py);
  const float det = a11 * a22 - a12 * a12;
  if (abs(det) <= 1e-6 * a11 * a22) return in.ab;
  const float s = (dot(px, d) * a22 - dot(py, d) * a12) / det, t = (a11 * dot(py, d) - a12 * dot(px, d)) / det;
  return in.ab + ax * s + ay * t;
}

// A block's one texel of art: a block an even number of texels wide has its centre on their corner, which each
// pixel would round its own way; the texel past the corner, always.
float2 blockAb(float2 ab, uint code) { return (code >> 5) != 0u ? ab + 0.25 / kTexels : ab; }

// The key's face code: the face's, its level in bits 5-6 (texelsun.slang blendMain steps by it).
// A translucent face's keys have a bit of their own (the glass entries set it): its slot's words are its view's,
// and a ray at a window's solid frame, looking for its block's light, took the clear glass's round it.
static bool gGlassKey = false;
uint2 terrainKey(VertexOut in, out float3 c, out uint face) {
  const float3 n = normalize(float3(snorm8(in.packed), snorm8(in.packed >> 8), snorm8(in.packed >> 16)));
  const uint level = terrainKeyLevel(in);
  c = terrainTexelCentre(in, n, level);
  face = faceCode(n) | (level << 5);
  return texelKey(c, gGlassKey ? face | 16u : face);
}
uint2 terrainKey(VertexOut in, out float3 c) {
  uint face;
  return terrainKey(in, c, face);
}

// The art's far filtering at this pixel, on its texel's cached colour
// (texelread.slang): the filtered colour over the texel's own (artFiltered),
// 1 up close. The +kFarEps keeps a near-black texel from blowing its light up.
static const float kFarEps = 0.02;
// Over a key's block (gCoarse), the pixel's own art (or filtered) over the
// block's centre's texel, the one the shade pass lit: the art stays each pixel's.
// texel_quality medium and low (kTexelQuality): the light's kept a block (its shadow, its ways in), but every
// texel takes it by its own normal map (texelread.slang): the texel's bumped normal and its art's AO, the face,
// and where in the block it is (from its -a -b corner, in sixteenths; a, b the face's axes, blendMain's).
// Far off they go over to the face's, as the art does to its mips: the maps have none.
// Bits: 0-3 and 4-7 where, 8-23 the normal (octByte), 24-28 the AO, 29-31 the face.
// Then its surface: z its reflection's Fresnel share (times how much brighter the sky is the way its bump
// reflects than the way the face does), w the sun's highlight on it, its light aside (both R11G11B10); kd the
// art's diffuse share, which goes on the art (x).
uint3 texelOwn(VertexOut in, float3 c, uint code, out float3 kd) {
  kd = float3(1.0, 1.0, 1.0);
  uint2 surface = uint2(0u, 0u);
  if (kTexelQuality < 2) return uint3(0u, 0u, 0u);
  const float3 n = normalize(float3(snorm8(in.packed), snorm8(in.packed >> 8), snorm8(in.packed >> 16)));
  float3 nb = n;
  float ao = 1.0;
  if (pbrOn()) {
    const uint face = (in.look >> 12) & 7u;
    const int2 texel = int2(floor(clamp(in.ab, 0.0, 0.99999) * kTexels));
    const int2 pixel = artPixel(texel, face);
    const int layer = int(in.look & 0xFFFu);
    float3 T, B;
    pbrBoxFrame(face, n, T, B);
    Pbr p = pbrAt(n, T, B, artMaps.Load(int4(pixel, 2 * layer, 0)), artMaps.Load(int4(pixel, 2 * layer + 1, 0)),
                  art.Load(int4(pixel, layer, 0)).rgb, normalize(sky.camera.xyz - in.world));
    const float k = smoothstep(0.75, 1.5, max(length(ddx(in.ab)), length(ddy(in.ab))) * kTexels);
    nb = p.n = normalize(lerp(p.n, n, k));
    ao = lerp(p.ao, 0.9, k);
    kd = p.kd;
    // (its bump turned back toward the face far off: there the two ways are one)
    const float turn = k >= 1.0 ? 1.0 : clamp(skyIrradianceGreen(pbrReflect(p, n)) / max(skyIrradianceGreen(pbrReflect(pbrTurned(p, n), n)), 1e-5), 0.25, 3.0);
    surface = uint2(rgbBits(p.F * turn), params.sun.y > 0.0 && dot(n, params.sun.xyz) > 0.0 ? rgbBits(pbrSpec(p, params.sun.xyz, sky.sunDir.w)) : 0u);
  }
  const uint f = code & 7u;
  uint2 at = uint2(8u, 8u);
  if (f < 6u) {
    const float size = kTexelMetres * float(keySide((code >> 5) & 3u)), texels = float(keySide((code >> 5) & 3u));
    const float3 d = (in.world - c) / size + 0.5;
    const float2 q = (f >> 1) == 0u ? d.yz : (f >> 1) == 2u ? d.xy : d.xz;
    at = min(uint2(round((floor(clamp(q, 0.0, 0.9999) * texels) + 0.5) / texels * 16.0)), uint2(15u, 15u));
  }
  return uint3(at.x | (at.y << 4) | (octByte(nb) << 8) | (uint(round(saturate(ao) * 31.0)) << 24) | (f << 29), surface);
}
uint artFarRatio(VertexOut in, float2 shadedAb, float3 kd = float3(1.0, 1.0, 1.0)) {
  const float2 gx = ddx(in.ab), gy = ddy(in.ab);
  const uint face = (in.look >> 12) & 7u;
  const int layer = int(in.look & 0xFFFu);
  const int2 texel = int2(floor(clamp(in.ab, 0.0, 0.99999) * kTexels));
  const float3 own = art.Load(int4(artPixel(texel, face), layer, 0)).rgb;
  const int2 at = int2(floor(clamp(shadedAb, 0.0, 0.99999) * kTexels));  // (blockAb's)
  const float3 shaded = all(at == texel) ? own : art.Load(int4(artPixel(at, face), layer, 0)).rgb;
  if ((uint(params.debug.x) & (kSkipArt | kSkipFarArt)) != 0) return rgbBits((own + kFarEps) / (shaded + kFarEps) * kd);
  const float3 far = artFiltered(own, in.ab, in.look, gx, gy);
  return rgbBits((far + kFarEps) / (shaded + kFarEps) * kd);
}

// The key pass: this pixel's texel (far off, its block: gCoarse).
[shader("fragment")]
KeyOut fsKey(VertexOut in) {
  gCoarse = true;
  gBlock = true;
  float3 c;
  uint face;
  KeyOut o;
  o.key = terrainKey(in, c, face);
  return o;
}

// The same for cut-out art: a texel under half alpha isn't there.
[shader("fragment")]
KeyOut fsKeyCut(VertexOut in) {
  float3 c;
  KeyOut o;
  o.key = terrainKey(in, c);
  if (cutGone(artAlpha(in), in.look)) discard;
  return o;
}

// The shade pass: the texel shaded in full at its centre by the pixel that claimed it.
// texel_quality medium and low: the cards' and rigs' shadow at each texel of a key's block (texelslot.slang's
// words 7 and 8): a shadow that moves with Bob, cheap to work out, so not a block's. A slope's: its middle's.
void blockCards(uint slot, float3 c, float3 n, uint code) {
  uint w0 = 0xFFFFFFFFu, w1 = 0xFFFFFFFFu;
  const float size = kTexelMetres * float(keySide((code >> 5) & 3u));
  const float cap = asfloat(fieldTiles[11]) * asfloat(fieldTiles[3]);
  if (dot(n, params.sun.xyz) > 0.0 && params.sun.y > 0.0 && (uint(params.debug.x) & kSkipSpriteShadow) == 0 &&
      (cards[0].x > 0.5 || (cards[0].z > 0.5 && rigsNear(c, params.sun.xyz, 64.0, cap, size)))) {
    const uint side = uint(kTexelQuality), f = code & 7u;
    float3 a = float3(0.0, 0.0, 0.0), b = a;
    if (f < 6u) {
      a[(f >> 1) == 0u ? 1 : 0] = size;
      b[(f >> 1) == 2u ? 1 : 2] = size;
    }
    const float R = asfloat(fieldTiles[9]);
    w0 = w1 = 0u;
    uint middle = 0u;
    for (uint k = 0u; k < side * side; ++k) {
      if (k == 0u || f < 6u) {
        const float2 u = f < 6u ? (float2(float(k % side), float(k / side)) + 0.5) / float(side) - 0.5 : float2(0.0, 0.0);
        middle = uint(round(sunCards(c + a * u.x + b * u.y, R, cap) * 63.0));
      }
      if (k < 5u) w0 |= middle << (6u * k);
      else w1 |= middle << (6u * (k - 5u));
    }
  }
  const uint x = texelBlockAt(slot, TEXEL_SLOTS);
  texelTable[x + 7u] = w0;
  texelTable[x + 8u] = w1;
}

PixelOut shadeTexel(VertexOut in) {
  float3 c;
  uint face;
  const uint2 key = terrainKey(in, c, face);
  const float2 abAtCentre = blockAb(terrainAbAt(in, c), face);  // derivatives: before any lane returns
  // Every pixel's own: its art over its texel's, and at texel_quality medium and low its texel in the block.
  PixelOut o;
  float3 kd = float3(1.0, 1.0, 1.0);
  uint3 own = uint3(0u, 0u, 0u);
  if (gBlock) own = texelOwn(in, c, face, kd);
  o.far = uint4(artFarRatio(in, gBlock ? abAtCentre : in.ab, kd), own);
  uint slot;
  if (!texelClaimed(in.position.xy, uint(params.misc.y), key, slot) || texelFresh(slot)) return o;
  VertexOut v = in;
  v.world = c;
  v.ab = abAtCentre;
  gDeferSun = true;
  const float outside = outsideShade(c, params.debug.yzw, params.light.w);
  const float3 base = shade(v).rgb;
  const float3 n = normalize(float3(snorm8(in.packed), snorm8(in.packed >> 8), snorm8(in.packed >> 16)));
  float3 at, as;
  skyAerialParts(c, at, as);  // the view's parts: the read puts them on the texel's light
  texelStore(slot, base, gSunPart, gSkyPart, gLampPart, c, n, face, at * outside, as, gPbr, gSunSpec);
  if (kTexelQuality > 1 && (face >> 5) != 0u) blockCards(slot, c, n, face);
  return o;
}
// The opaque faces' (keyed in blocks far off, as fsKey keyed them) and the cut-outs' (each texel, as fsKeyCut).
[shader("fragment")]
[earlydepthstencil]
PixelOut fsShade(VertexOut in) {
  gCoarse = true;
  gBlock = true;
  return shadeTexel(in);
}
[shader("fragment")]
[earlydepthstencil]
PixelOut fsShadeCut(VertexOut in) {
  if (cutGone(artAlpha(in), in.look)) discard;  // a clear texel: what's behind it is the pixel's
  return shadeTexel(in);
}

// The nearest glass's texel a pixel (the glass key pass: after the key pass,
// its depth tested not written, the faces farthest first so the nearest's is
// the one left); their pixels' slots after 2 x slots (render/texel_cache.cpp).
uint glassSlotAt(float2 frag) { return uint(params.misc.z) / 2u + uint(frag.y) * (uint(params.misc.y) & 8191u) + uint(frag.x); }

[shader("fragment")]
uint2 fsKeyGlass(VertexOut in) : SV_Target0 {
  gGlassKey = true;
  gBlock = true;
  float3 c;
  const uint2 key = terrainKey(in, c);
  // Every glass texel, however small: each traces its own view through (texelgi.slang glassMain).
  if (glassGone(artAlpha(in))) discard;  // a solid texel: the key pass keyed it
  return key;
}

// The claiming pixel's glass fragment: its texel listed for glassLampMain
// (after the texel list's work lists: 24 + 7 x slots, render/terrain.h
// glassAt; 5 words a texel: slot, centre, normal and the cards' bit 24) with
// its PBR surface words, the rest as the shade pass leaves them (the slot
// isn't in the texel list: no other pass touches its words).
static const uint kGlassMost = 65536;  // texellamp.slang's, render/terrain.h kGlassMost
[shader("fragment")]
[earlydepthstencil]
void fsShadeGlass(VertexOut in) {
  gGlassKey = true;
  gBlock = true;
  float3 c;
  uint face;
  const uint2 key = terrainKey(in, c, face);
  const float2 abAtCentre = blockAb(terrainAbAt(in, c), face);  // derivatives: before any lane returns
  const float3 n = normalize(float3(snorm8(in.packed), snorm8(in.packed >> 8), snorm8(in.packed >> 16)));
  // A key's block (texel_quality medium and low) is traced from one texel of it that's glass: its centre can be
  // on a window's frame, or on the corner of four texels. The steps from the centre to the texels round it:
  const uint side = keySide((face >> 5) & 3u);
  const bool even = (side & 1u) == 0u;
  float3 T, B;
  pbrBoxFrame((in.look >> 12) & 7u, n, T, B);
  T *= kTexelMetres * (even ? 0.5 : 1.0), B *= kTexelMetres * (even ? 0.5 : 1.0);
  const float2 abC = terrainAbAt(in, c), abT = terrainAbAt(in, c + T) - abC, abB = terrainAbAt(in, c + B) - abC;
  if (glassGone(artAlpha(in))) return;
  const uint pixel = glassSlotAt(in.position.xy);
  const uint slot = pixelSlot[pixel];
  // Claimed by the pixel's own index (texeltable.slang insertBlock).
  if (slot == kNoSlot || texelTable[texelRemap(slot * 4u, TEXEL_SLOTS)] != key.y ||
      texelTable[texelRemap(slot * 4u + 1u, TEXEL_SLOTS)] != texelClaim(pixel - uint(params.misc.z) / 2u, uint(params.misc.y) >> 13)) return;
  VertexOut v = in;
  v.world = c;
  v.ab = abAtCentre;
  gDeferSun = true;  // no sun or lights here: the surface (gPbr) and whether the cards shadow the lights (gLampCards)
  shade(v);
  texelStoreSurface(slot, gPbr, float3(0.0, 0.0, 0.0));
  const uint at = 24u + 7u * (uint(params.misc.z) / 4u);
  uint i;
  InterlockedAdd(texelList[at], 1u, i);
  if (i >= kGlassMost) return;  // past the list: fsBlend works its lights out a pixel at a time
  const uint e = at + 8u + i * 5u;
  float3 centre = texelCentre(c, n, kTexelMetres * float(side));
  if (side > 1u) {
    static const float2 kRound[8] = {float2(1, 1), float2(-1, 1), float2(1, -1), float2(-1, -1),
                                     float2(1, 0), float2(-1, 0), float2(0, 1), float2(0, -1)};
    VertexOut g = in;
    g.ab = abC;
    if (even || glassGone(artAlpha(g))) {
      for (uint k = 0u; k < (even ? 4u : 8u); ++k) {
        g.ab = abC + abT * kRound[k].x + abB * kRound[k].y;
        if (glassGone(artAlpha(g))) continue;
        centre += T * kRound[k].x + B * kRound[k].y;
        break;
      }
    }
  }
  texelList[e] = slot;
  texelList[e + 1u] = asuint(centre.x);
  texelList[e + 2u] = asuint(centre.y);
  texelList[e + 3u] = asuint(centre.z);
  const int3 q = int3(round(n * 127.0));
  texelList[e + 4u] = (uint(q.x) & 255u) | ((uint(q.y) & 255u) << 8) | ((uint(q.z) & 255u) << 16) | (gLampCards ? 0x1000000u : 0u);
}


// Opaque art: no discard, so the GPU can drop hidden fragments early (a
// phone's tile GPU stops doing that for a whole pipeline that discards).
[shader("fragment")]
float4 fsOpaque(VertexOut in) : SV_Target {
  artFarAt(in.ab);
  return float4(skyAerial(shade(in).rgb * outsideShade(in.world, params.debug.yzw, params.light.w), in.world), 1.0);
}

// BXSS (bxss.slang; Tier C): the same two, with the word its resolve finds the face by beside the colour,
// and the alpha that says the pixel is still this face when the frame's drawn. A lifting block's says it's one (bit 11: no art has 2048 layers).
// Tier B: the key pass writes the words (fsKeyCode), the texel cache's read the alpha.
static const float kBxssFace = 2.0;
struct CodeOut {
  float4 colour : SV_Target0;
  uint code : SV_Target1;
};
// The word (bxss.slang): 0 for none. With the cut-out bit a stained window's face is its frame, without it its glass.
uint bxssCode(VertexOut in, bool cut) {
  const uint look = in.look;
  if ((look & kBoxedLook) == 0u) return 0u;
  if ((look & 0x8000u) != 0u) cut = (in.packed & 0x2000000u) != 0u;  // a face a lifted block hid: all drawn with the cut-outs
  return (look & 0x77FFu) | ((in.packed & 0x1000000u) >> 13) | (((look >> 17) & 0xFFFu) << 15) | (cut ? 0x8000000u : 0u) | ((look >> 30) << 28) |
         ((look & kGlassLook) != 0u ? 0x80000000u : 0u);
}
CodeOut coded(float4 colour, VertexOut in, bool cut) {
  CodeOut o;
  o.code = bxssCode(in, cut);
  o.colour = float4(colour.rgb, o.code != 0u ? kBxssFace : 1.0);
  return o;
}
[shader("fragment")]
CodeOut fsOpaqueCode(VertexOut in) {
  artFarAt(in.ab);
  return coded(float4(skyAerial(shade(in).rgb * outsideShade(in.world, params.debug.yzw, params.light.w), in.world), 1.0), in, false);
}
[shader("fragment")]
CodeOut fsCutCode(VertexOut in) {
  artFarAt(in.ab);
  const float4 c = shade(in);
  if (cutGone(c.a, in.look)) discard;
  return coded(float4(skyAerial(c.rgb * outsideShade(in.world, params.debug.yzw, params.light.w), in.world), 1.0), in, true);
}

struct KeyCodeOut {
  uint2 key : SV_Target0;
  uint code : SV_Target1;
};
[shader("fragment")]
KeyCodeOut fsKeyCode(VertexOut in) {
  KeyCodeOut o;
  o.key = fsKey(in).key;
  o.code = bxssCode(in, false);
  return o;
}
[shader("fragment")]
KeyCodeOut fsKeyCutCode(VertexOut in) {
  KeyCodeOut o;
  o.key = fsKeyCut(in).key;
  o.code = bxssCode(in, true);
  return o;
}

// The glass while it's traced (TexelCache::glassTraced; no debug view): the pixel's nearest glass takes its view
// from its slot, its highlights over it, opaque; what's behind it isn't drawn. fsBlend without all a forward
// glass needs (marches, GI, the lights), which made every pixel of it wait on a shader of that size. A texel not
// traced yet (a frame or two, till its job's back) is its tint over what's behind it.
[shader("fragment")]
float4 fsBlendTraced(VertexOut in) : SV_Target {
  gGlassKey = true;
  gBlock = true;
  float3 c;
  const uint2 key = terrainKey(in, c);
  const float a = artAlpha(in);
  if (glassGone(a)) discard;  // a solid texel: drawn with the cut-outs
  const uint slots = TEXEL_SLOTS;
  const uint slot = pixelSlot[glassSlotAt(in.position.xy)];
  if (slot != kNoSlot) {
    const uint now = (uint(params.misc.y) >> 13 & 511u) + 1u;
    const uint tag = texelTable[texelRemap(slots * 16u + slot, slots)];
    if (tag != 0u && tag <= 512u && ((now - tag) & 511u) < kGlassKept) {
      if (texelTable[texelRemap(slot * 4u, slots)] != key.y) discard;  // behind it
      const uint d = uint(params.misc.z) + slot * 4u, q = slots * 17u + slot * 2u;
      const uint w1 = texelTable[texelRemap(d + 1u, slots)], w2 = texelTable[texelRemap(d + 2u, slots)];
      const uint t0 = texelTable[texelRemap(q, slots)], t1 = texelTable[texelRemap(q + 1u, slots)];
      gGlassSpec = float3(halfValue(w1 >> 16), halfValue(w2 & 0xFFFFu), halfValue(w2 >> 16));
      gGlassSun = rgbValue(texelTable[texelRemap(slots * 20u + slot, slots)]);
      const float3 traced = float3(halfValue(t0 & 0xFFFFu), halfValue(t0 >> 16), halfValue(t1 & 0xFFFFu));
      return float4(skyAerial((traced + glassTracedHighlights(in)) * outsideShade(in.world, params.debug.yzw, params.light.w), in.world), 1.0);
    }
  }
  const float3 n = normalize(float3(snorm8(in.packed), snorm8(in.packed >> 8), snorm8(in.packed >> 16)));
  const int2 pixel = artPixel(int2(floor(clamp(in.ab, 0.0, 0.99999) * kTexels)), (in.look >> 12) & 7u);
  const float3 tint = art.Load(int4(pixel, int(in.look & 0xFFFu), 0)).rgb;
  return float4(skyAerial(tint * skyIrradiance(n) * (0.25 / kPi) * outsideShade(in.world, params.debug.yzw, params.light.w), in.world), a);
}

// ... with its word for BXSS: a traced texel is one colour, as a solid one's is (not blended here: its tint over what's
// behind it, the frame or two before it's traced, is its tint alone).
[shader("fragment")]
CodeOut fsBlendTracedCode(VertexOut in) {
  return coded(fsBlendTraced(in), in, false);
}

[shader("fragment")]
float4 fsBlend(VertexOut in) : SV_Target {
  gGlassKey = true;
  // The nearest glass's texel's lights and sun, lit once for it (misc.y bit 22: its texels claimed this frame),
  // and its view traced (glassMain: the glass tint word holds this frame's tag).
  float3 traced = float3(0.0, 0.0, 0.0);
  if ((uint(params.misc.y) & 0x400000u) != 0u) {
    gBlock = true;
    float3 c;
    const uint2 key = terrainKey(in, c);
    const uint slot = pixelSlot[glassSlotAt(in.position.xy)];
    const uint d = uint(params.misc.z) + slot * 4u;
    // Lit by glassLampMain in the last kGlassKept frames (word 3 its frame; a texel past the list isn't).
    const uint now = (uint(params.misc.y) >> 13 & 511u) + 1u;
    const uint tag = slot != kNoSlot ? texelTable[texelRemap(uint(params.misc.z) / 4u * 16u + slot, TEXEL_SLOTS)] : 0u;
    const bool isTraced = tag != 0u && tag <= 512u && ((now - tag) & 511u) < kGlassKept;
    const bool mine = slot != kNoSlot && texelTable[texelRemap(slot * 4u, TEXEL_SLOTS)] == key.y;
    if (isTraced && !mine) discard;  // behind the pixel's nearest glass, whose view goes over it opaque
    const uint lampTag = mine ? texelTable[texelRemap(d + 3u, TEXEL_SLOTS)] : 0u;
    if (lampTag != 0u && lampTag <= 512u && ((now - lampTag) & 511u) < kGlassKept) {
      const uint w0 = texelTable[texelRemap(d, TEXEL_SLOTS)], w1 = texelTable[texelRemap(d + 1u, TEXEL_SLOTS)],
                 w2 = texelTable[texelRemap(d + 2u, TEXEL_SLOTS)];
      gGlassLamp = float3(halfValue(w0 & 0xFFFFu), halfValue(w0 >> 16), halfValue(w1 & 0xFFFFu));
      gGlassSpec = float3(halfValue(w1 >> 16), halfValue(w2 & 0xFFFFu), halfValue(w2 >> 16));
      gGlassSun = rgbValue(texelTable[texelRemap(uint(params.misc.z) / 4u * 20u + slot, TEXEL_SLOTS)]);
      gGlassHave = true;
      // Traced as lately (texelgi.slang glassMain).
      if (isTraced) {
        const uint q = uint(params.misc.z) / 4u * 17u + slot * 2u;
        const uint t0 = texelTable[texelRemap(q, TEXEL_SLOTS)], t1 = texelTable[texelRemap(q + 1u, TEXEL_SLOTS)];
        traced = float3(halfValue(t0 & 0xFFFFu), halfValue(t0 >> 16), halfValue(t1 & 0xFFFFu));
        gGlassTraced = true;
      }
    } else if (mine && lampTag == 0u) {
      // Just come into view, its lights not back yet (a job's, a frame or two): its tint alone.
      gGlassLamp = gGlassSpec = gGlassSun = float3(0.0, 0.0, 0.0);
      gGlassHave = true;
    }
  }
  if (glassGone(artAlpha(in))) discard;  // a solid texel: drawn with the cut-outs
  // Traced: its view and its highlights, opaque (what's behind is in its view).
  if (gGlassTraced && glassView() != 0u) return float4(traced, 1.0);  // glass_view: glassMain's alone
  if (gGlassTraced && pbrView() == 0u)
    return float4(skyAerial((traced + glassTracedHighlights(in)) * outsideShade(in.world, params.debug.yzw, params.light.w), in.world), 1.0);
  artFarAt(in.ab);
  const float4 c = shade(in);
  return float4(skyAerial(c.rgb * outsideShade(in.world, params.debug.yzw, params.light.w), in.world), c.a);
}
