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
// The voxel AO (WebBXB core/voxelao.js): each face carries its four corners'
// openness, and is blended between them at the texel - 24 a block - so the
// shading falls in whole texels like everything else. The box light is read
// at the texel's centre too, filtered over the light cells round it.
//
// Two fragment entries: fsMain for solid and cut-out art (a texel under half
// alpha is discarded), fsBlend for translucent art (its alpha blended).
//
// Sprites shadow the sun through cards (render/terrain.h): each card -
// upright at the sprite's feet, facing the sun, its frame as the sun sees it -
// blocks the sun where a ray toward it meets a solid pixel. The rays start
// where the box light's do, at the centres of the light cells in front of the
// face, and blend as its read does (the four nearest across the face), so a
// sprite's shadow steps and softens like the blocks'.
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
// The sprite sheets (sprite.slang has the frame layout) and this frame's shadow
// cards: [0].x the count, then per card (feet xyz, world facing or -1) and (layer, column, row the sun
// sees, feet's pixel row).
[[vk::binding(4, 0)]] Texture2DArray<float4> sheets;
[[vk::binding(5, 0)]] StructuredBuffer<float4> cards;
static const float kFrame = 32.0;
static const float kPixelsPerMetre = 16.0;

static const float kPi = 3.14159265;
static const float kTexels = 24.0;           // a block's texels
static const float kTexelMetres = 1.5 / 24.0;
static const float kAOMin = 0.45;            // the most enclosed corner
static const float kAmbientDiffuse = 0.95;   // of three's ambient, what reaches the diffuse layer

struct VertexIn {
  [[vk::location(0)]] float3 pos : POSITION;
  [[vk::location(1)]] float2 ab : TEXCOORD0;
  [[vk::location(2)]] uint packed : TEXCOORD1;
  [[vk::location(3)]] uint look : TEXCOORD2;
};

struct VertexOut {
  float4 position : SV_Position;
  float2 ab : TEXCOORD0;
  nointerpolation uint packed : TEXCOORD1;
  float3 world : TEXCOORD2;
  nointerpolation uint look : TEXCOORD3;
};

[shader("vertex")]
VertexOut vsMain(VertexIn in) {
  // The block this vertex is on: a step in from the face, toward its middle.
  const uint d = (in.look >> 12) & 7u;
  const float s = (d & 1u) != 0u ? -1.0 : 1.0;
  const float3 n = d < 2u ? float3(s, 0, 0) : (d < 4u ? float3(0, s, 0) : float3(0, 0, s));
  const float3 t1 = d < 2u ? float3(0, 1, 0) : float3(1, 0, 0);
  const float3 t2 = d < 4u ? float3(0, 0, 1) : float3(0, 1, 0);
  const float3 inward = in.pos - n * 0.02 + (t1 * (0.5 - in.ab.x) + t2 * (0.5 - in.ab.y)) * 0.02;
  const int3 cell = int3(floor(inward / 1.5 + 0.5));
  // Lifted, it shrinks into the cell's centre, and at the end collapses.
  const float lifted = liftAt(cell, params.debug.yzw);
  const float3 centre = float3(cell) * 1.5;
  // A face a lifted block hid shows only while the block across it is lifted
  // (WebBXB occlusionRevealTSL); otherwise it collapses, drawing nothing.
  const bool hidden = (in.look & 0x8000u) != 0u && liftAt(cell + int3(n), params.debug.yzw) <= 0.0;
  const float4 p = float4(lifted >= 0.999 || hidden ? centre : centre + (in.pos - centre) * (1.0 - lifted), 1.0);
  VertexOut out;
  out.position = float4(dot(params.row0, p), dot(params.row1, p), dot(params.row2, p), dot(params.row3, p));
  out.ab = in.ab;
  out.packed = in.packed;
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
  const int last = int(kTexels) - 1;
  switch (d) {
    case 0: return int2(last - t.y, last - t.x);  // +x
    case 1: return int2(t.y, last - t.x);         // -x
    case 2: return int2(t.x, t.y);                // +y
    case 3: return int2(t.x, last - t.y);         // -y
    case 4: return int2(t.x, last - t.y);         // +z
    default: return int2(last - t.x, last - t.y); // -z
  }
}

// How much sun reaches p past the sprites' cards: 0 or 1.
float spriteSun(float3 p) {
  const float3 L = params.sun.xyz;
  const float flat = length(L.xz);
  if (flat < 1e-3) return 1.0;  // straight overhead, a card has no shadow
  const float3 toward = float3(L.x, 0.0, L.z) / flat;  // each card's face, toward the sun
  const float3 right = float3(toward.z, 0.0, -toward.x);
  const float size = kFrame / kPixelsPerMetre;
  const int count = int(cards[0].x);
  for (int i = 0; i < count; ++i) {
    const float3 feet = cards[1 + 2 * i].xyz;
    const float4 frame = cards[2 + 2 * i];
    const float t = dot(feet - p, toward) / dot(L, toward);
    if (t <= 0.0) continue;
    const float3 hit = p + L * t;
    const float u = dot(hit - feet, right) / size + 0.5;
    const float v = (hit.y - feet.y) / size + (kFrame - frame.w) / kFrame;  // up from the frame's bottom
    if (u < 0.0 || u >= 1.0 || v < 0.0 || v >= 1.0) continue;
    const int2 pixel = int2(floor(float2(u, 1.0 - v) * kFrame));
    const int2 at = int2(int(frame.y), int(frame.z)) * int(kFrame) + clamp(pixel, 0, int(kFrame) - 1);
    if (sheets.Load(int4(at, int(frame.x), 0)).a >= 0.5) return 0.0;
  }
  return 1.0;
}

// Whether any card's shadow can reach the light cells round p (within two
// cells of it): p's own ray to the sun meets a card's plane within that much
// of the card. Most of the screen is far from every sprite; this one test
// spares it the four below (they were half the terrain's cost on a phone).
bool nearCard(float3 p) {
  const float3 L = params.sun.xyz;
  const float flat = length(L.xz);
  if (flat < 1e-3) return false;
  const float3 toward = float3(L.x, 0.0, L.z) / flat;
  const float3 right = float3(toward.z, 0.0, -toward.x);
  const float size = kFrame / kPixelsPerMetre;
  const float m = 2.0 / grid.origin.w;                     // two light cells, in metres
  const float mu = m / size, mv = m * (1.0 + abs(L.y) / flat) / size;  // a point m away moves the hit this much
  const int count = int(cards[0].x);
  for (int i = 0; i < count; ++i) {
    const float3 feet = cards[1 + 2 * i].xyz;
    const float4 frame = cards[2 + 2 * i];
    const float t = dot(feet - p, toward) / flat;
    if (t <= -m / flat) continue;
    const float3 hit = p + L * t;
    const float u = dot(hit - feet, right) / size + 0.5;
    const float v = (hit.y - feet.y) / size + (kFrame - frame.w) / kFrame;
    if (u >= -mu && u <= 1.0 + mu && v >= -mv && v <= 1.0 + mv) return true;
  }
  return false;
}

// The sprites' shadow at a face, on the box light's scale: the cards tested
// from the four light-cell centres nearest p in the layer in front of the
// face (n: its normal), blended with the weights the box light's filtered
// read gives them.
float spriteSunCells(float3 p, float3 n) {
  if (!nearCard(p)) return 1.0;
  const float3 u = cellAt(p + n * (0.5 / grid.origin.w));  // light cell coordinates, centres whole
  const float3 an = abs(n);
  const int axis = an.x >= an.y && an.x >= an.z ? 0 : (an.y >= an.z ? 1 : 2);
  const int t1 = axis == 0 ? 1 : 0, t2 = axis == 2 ? 1 : 2;
  const float3 base = floor(u);
  const float3 w = u - base;
  float sum = 0.0;
  for (int k = 0; k < 4; ++k) {
    float3 c = base;
    c[axis] = round(u[axis]);
    c[t1] += float(k & 1);
    c[t2] += float(k >> 1);
    const float weight = ((k & 1) != 0 ? w[t1] : 1.0 - w[t1]) * ((k >> 1) != 0 ? w[t2] : 1.0 - w[t2]);
    if (weight > 0.0) sum += weight * spriteSun((c + grid.origin.xyz) / grid.origin.w);
  }
  return sum;
}

// Whether a card stands between p and a light at L, solid where the ray meets it.
static const int kRowFor[4] = {0, 3, 2, 1};  // render/sprites.cpp lpcRow: a facing on screen, LPC's row
bool cardBlocks(float3 p, float3 L) {
  const float size = kFrame / kPixelsPerMetre;
  const float3 dir = L - p;
  const int count = int(cards[0].x);
  for (int i = 0; i < count; ++i) {
    const float4 feet = cards[1 + 2 * i];
    const float4 frame = cards[2 + 2 * i];
    const float2 to = L.xz - feet.xz;
    const float flat = length(to);
    if (flat < 1e-3) continue;
    const float3 toward = float3(to.x, 0.0, to.y) / flat;
    const float denom = dot(dir, toward);
    if (abs(denom) < 1e-6) continue;
    const float t = dot(feet.xyz - p, toward) / denom;
    if (t <= 0.0 || t >= 1.0) continue;
    const float3 hit = p + dir * t;
    const float3 right = float3(toward.z, 0.0, -toward.x);
    const float u = dot(hit - feet.xyz, right) / size + 0.5;
    const float v = (hit.y - feet.y) / size + (kFrame - frame.w) / kFrame;
    if (u < 0.0 || u >= 1.0 || v < 0.0 || v >= 1.0) continue;
    // The row the light sees: as lpcRow takes the sun's quarter.
    int row = int(frame.z);
    if (feet.w >= 0.0) {
      const int turn = int(round(atan2(to.x, to.y) / (kPi * 0.5)));
      row = kRowFor[(((int(feet.w) + turn) % 4) + 4) % 4];
    }
    const int2 pixel = int2(floor(float2(u, 1.0 - v) * kFrame));
    const int2 at = int2(int(frame.y), row) * int(kFrame) + clamp(pixel, 0, int(kFrame) - 1);
    if (sheets.Load(int4(at, int(frame.x), 0)).a >= 0.5) return true;
  }
  return false;
}

// Whether any card's shadow from a light at L can reach the light cells round
// p (within two cells of it): p's own ray meets a card within that much of
// it (moving p moves the hit no further). The four tests below run only then.
bool nearLampCard(float3 p, float3 L) {
  const float size = kFrame / kPixelsPerMetre;
  const float m = 2.0 / grid.origin.w;
  const float mu = m / size;
  const float3 dir = L - p;
  const int count = int(cards[0].x);
  for (int i = 0; i < count; ++i) {
    const float4 feet = cards[1 + 2 * i];
    const float4 frame = cards[2 + 2 * i];
    const float2 to = L.xz - feet.xz;
    const float flat = length(to);
    if (flat < 1e-3) continue;
    const float3 toward = float3(to.x, 0.0, to.y) / flat;
    const float denom = dot(dir, toward);
    if (abs(denom) < 1e-6) continue;
    const float t = dot(feet.xyz - p, toward) / denom;
    if (t >= 1.0 || t * abs(denom) < -m) continue;
    const float3 hit = p + dir * t;
    const float u = dot(hit - feet.xyz, float3(toward.z, 0.0, -toward.x)) / size + 0.5;
    const float v = (hit.y - feet.y) / size + (kFrame - frame.w) / kFrame;
    if (u >= -mu && u <= 1.0 + mu && v >= -mu && v <= 1.0 + mu) return true;
  }
  return false;
}

// What's left of the lights' read at a face past the cards: per channel, the
// brightest light no card blocks over the brightest of all that reach it. On
// the box light's scale, as spriteSunCells: tested from the four light-cell
// centres nearest p in the layer in front of the face, blended.
float3 lampCards(float3 p, float3 n) {
  const int count = int(lamps[0].x);
  const float3 u = cellAt(p + n * (0.5 / grid.origin.w));
  const float3 an = abs(n);
  const int axis = an.x >= an.y && an.x >= an.z ? 0 : (an.y >= an.z ? 1 : 2);
  const int t1 = axis == 0 ? 1 : 0, t2 = axis == 2 ? 1 : 2;
  const float3 base = floor(u);
  const float3 w = u - base;
  float3 all = float3(0.0, 0.0, 0.0), open = all;
  for (int i = 0; i < count; ++i) {
    const float4 a = lamps[1 + 2 * i], b = lamps[2 + 2 * i];
    const float3 L = (a.xyz + grid.origin.xyz) / grid.origin.w;
    const float d = length(L - p) * grid.origin.w;  // in cells, as the list has the reaches
    const float3 v = b.rgb * lampBand(d, a.w, b.w, lamps[0].z, lamps[0].w);
    if (!any(v > 0.0)) continue;
    all = max(all, v);
    if (!nearLampCard(p, L)) {
      open = max(open, v);
      continue;
    }
    float seen = 0.0;
    for (int k = 0; k < 4; ++k) {
      float3 c = base;
      c[axis] = round(u[axis]);
      c[t1] += float(k & 1);
      c[t2] += float(k >> 1);
      const float weight = ((k & 1) != 0 ? w[t1] : 1.0 - w[t1]) * ((k >> 1) != 0 ? w[t2] : 1.0 - w[t2]);
      if (weight > 0.0 && !cardBlocks((c + grid.origin.xyz) / grid.origin.w, L)) seen += weight;
    }
    open = max(open, v * seen);
  }
  return float3(all.x > 0.0 ? open.x / all.x : 1.0, all.y > 0.0 ? open.y / all.y : 1.0, all.z > 0.0 ? open.z / all.z : 1.0);
}

// The face lit: its art's colour (alpha in a) under the light.
// Parts of the shading left out, for profiling (terrain_skip): each alone
// shows what it costs in gpuprofile.
static const uint kSkipSpriteShadow = 1;  // the cards' tests (spriteSunCells, lampCards)
static const uint kSkipTint = 2;          // the sun's colour through glass
static const uint kSkipBoxLight = 4;      // the box light's reads
static const uint kSkipArt = 8;           // the texture read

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
  // The corners' openness, in thirds, and the blend at this texel's centre.
  const float c00 = float((in.packed >> 24) & 3) / 3.0, c10 = float((in.packed >> 26) & 3) / 3.0;
  const float c01 = float((in.packed >> 28) & 3) / 3.0, c11 = float((in.packed >> 30) & 3) / 3.0;
  const float2 t = (float2(texel) + 0.5) / kTexels;
  const float open = lerp(lerp(c00, c10, t.x), lerp(c01, c11, t.x), t.y);
  const float ao = kAOMin + (1.0 - kAOMin) * open;

  BoxLit lit;
  lit.sun = float3(1.0, 1.0, 1.0);
  lit.sky = 1.0;
  lit.lamp = float3(0.0, 0.0, 0.0);
  if (params.light.z > 0.5 && (skip & kSkipBoxLight) == 0) lit = boxLitAt(texelCentre(in.world, n), n, (skip & kSkipTint) == 0);
  const float ambient = params.light.x * ao * kAmbientDiffuse * lerp(params.light.y, 1.0, lit.sky);
  float3 sun = params.sun.w * lit.sun * max(dot(n, params.sun.xyz), 0.0);
  if (any(sun > 0.0) && (skip & kSkipSpriteShadow) == 0) sun *= spriteSunCells(texelCentre(in.world, n), n);
  if (any(lit.lamp > 0.0) && cards[0].x > 0.5 && (skip & kSkipSpriteShadow) == 0) {
    lit.lamp *= lampCards(texelCentre(in.world, n), n);
  }
  return float4(albedo.rgb * (ambient + sun + lit.lamp * ao) / kPi, albedo.a);
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  const float4 c = shade(in);
  if (c.a < 0.5) discard;
  return float4(c.rgb * outsideShade(in.world, params.debug.yzw, params.light.w), 1.0);
}

[shader("fragment")]
float4 fsBlend(VertexOut in) : SV_Target {
  const float4 c = shade(in);
  return float4(c.rgb * outsideShade(in.world, params.debug.yzw, params.light.w), c.a);
}
