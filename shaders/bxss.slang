// --- BXSS, Box Super Sampling: the scene drawn small, rebuilt at the picture's size ---
//
// The scene is drawn small (the `bxss` presets) and rebuilt from what its
// pixels saw. Everything in it is made of texels, each lit once: a block's
// face, a model's, a rig's, a leaf's, a sprite's card. So a full-size pixel
// needn't be filtered from its small neighbours: its own ray is met with the
// faces the 2 x 2 small pixels round it saw, the nearest one it really hits
// wins, and the texel it lands in is worked out exactly. Where one of the four
// saw that texel, its colour is the texel's colour. Where none did, the
// closest of them on that face lends its light (its colour over its art's) to
// the texel's own art. Colours are never mixed across a texel's edge.
//
// What the small draw leaves:
//   codes  a word a pixel, which face it shows (0: none). By its kind, bits
//          28-30: 0-3 a block's (terrain.slang bxssCode): bits 0-10 the art's
//          layer, 11 its block is lifting (shrunk toward its middle), 12-14 the face d, 15-26 its rectangle on its block in Grid
//          cells (a from, a to, b from, b to, three bits each), 27 cut-out
//          art, 31 stained glass (with 27 its solid frame, without its glass);
//          kinds 1 and 2 a slope's side (the triangle under its line, rising
//          or falling along the level axis), 3 a slope's plane (15-17 its
//          rise in Grid cells, 18-19 which way is up it: E, W, S, N). Its
//          plane and block come from the depth. 4 a model's quad, 5 a rig's
//          face, 6 a leaf's quad, 7 a sprite: bits 0-27 its index in the
//          draws' buffers, which hold its plane, edges and art.
//   the scene's alpha  over kFace where the pixel is still that face: what's
//          drawn over it with no word leaves 1, what's blended over it takes
//          its share. Those are shown as they were drawn, sharply
//          interpolated between their own pixels.
//
// Smoothing (the edge AA), within one pixel of the picture: a pixel whose
// nearest texel edge passes through it takes what's across that edge by the
// share of the pixel past it. Where a face ends against another (bxss_smooth)
// a pixel wide, from the small pixel nearest to there; between the texels of
// one plane as wide as the look setting says (bxss_edges: off, half, one), both
// axes, the next texel's art in this one's light. (Working the pixel out again
// across its edge comes a little nearer the truth, at four times the cost.)
//
// BXSS-T (kTemporal): the small draw's pixels sit at another place each frame
// (a Halton sequence), and each pixel of the picture keeps what it showed: its
// colour, the texel's identity, its face's word and distance. A texel none of
// this frame's four saw takes its colour from there, found by where it was
// last frame and only if it's the same texel, so nothing is smeared; kept
// within what light this frame sees on that face, so a shadow passing over it
// doesn't lag. A face too thin for this frame's small pixels is met again from
// its kept word, unless one of them looks through where it should be.
//
// The picture is drawn in tiles (tilesMain sorts them): where the small pixels
// round a tile saw nothing but whole, solid block faces (and what has no word),
// this shader with all the rest left out (kPlain); where they saw one plane of
// one such face only (and, BXSS-T, last frame's picture did there too), no face
// can end, and flatAt is all there is (kFlat); where they saw blocks and models,
// none of them lifting, it's without the rigs, leaves and sprites (kSolid); else
// all of it. One shader for them all cost every pixel the whole of it (0.7 ms
// at 1440p).
//
// bxss_view colours each pixel by how it was found (kHow).

#include "scale.slang"
#include "leafcommon.slang"
#include "interiorcommon.slang"
#include "agx.slang"

[[vk::constant_id(13)]] const bool kTemporal = false;
[[vk::constant_id(14)]] const bool kPlain = false;  // a tile of plain block faces
[[vk::constant_id(15)]] const bool kFlat = false;   // ... of one plane's
[[vk::constant_id(16)]] const bool kSolid = false;  // a tile of blocks and models

// The draws' own (set 0: terrain.cpp).
[[vk::binding(4, 0)]] Texture2DArray<float4> sheets;
[[vk::binding(11, 0)]] StructuredBuffer<int4> quads;
[[vk::binding(12, 0)]] Texture2DArray<float4> atlas;
[[vk::binding(26, 0)]] Sampler2DArray<float4> art;  // the terrain's, with its mips
[[vk::binding(30, 0)]] StructuredBuffer<float4> rigFaces;
[[vk::binding(31, 0)]] Texture2DArray<float4> skins;

static const int kSprites = 8;
static const int kPathPoints = 64, kOutlineBoxes = 16;
struct Frame {
  float4 eye;       // the camera; w: a point's distance along the view is 1 / (a x its depth + b): a
  float4 d0;        // a pixel's ray: d0 + dx x ndc.x + dy x ndc.y, its length along the view 1; w: b
  float4 dx, dy;    // w: how far the small draw's pixels are moved this frame, in small pixels (x, y)
  // Last frame's; w: 1 with a history; the models' time then, and now; 1 when the rigs' faces are last frame's, moved.
  float4 eyeWas, d0Was, dxWas, dyWas;
  float4 rowWas0, rowWas1, rowWas3;  // last frame's view-projection, its x, y and w rows
  float4 size;      // the picture's, the small draw's
  float4 look;      // x texel edges' smoothing in pixels, y 1: the faces' ends', z bxss_view, w the frames a texel is kept
  float4 card;      // the sprites': x the camera's heading, y the feet's pixel row
  float4 lift;      // xyz the lift mask's origin (terrain.slang's debug.yzw)
  float4 sprites[2 * kSprites];  // each: its feet, -; its layer, column, row, -
  // The overlays, drawn here at the picture's size (overlayAt), not in the small draw: x the tile borders (0-2), y the
  // path's points, z the outline's boxes.
  float4 overlays;
  float4 overlayRect;  // where they can show: uv low (xy), high (zw)
  float4 borders[2 * 4];  // each: its colour (a the opacity), middle (xz; w the half-size), the heights round it (2)
  float4 pathColour;      // a the opacity
  float4 pathBox;         // x, z low, x, z high, widened by the path's width
  float4 pathWidth;       // x
  float4 path[kPathPoints];
  float4 outlineColour;   // a the opacity
  float4 outlineGrow;     // x
  float4 outline[2 * kOutlineBoxes];  // each: its low corner, its high
};
[[vk::binding(0, 1)]] ConstantBuffer<Frame> u;
[[vk::binding(1, 1)]] Sampler2D scene;
[[vk::binding(2, 1)]] Texture2D<uint> codes;
[[vk::binding(3, 1)]] Texture2D<float> depth;
[[vk::binding(4, 1)]] SamplerState near4;  // for the gathers: the edge clamped
// BXSS-T's: x the colour (RGB9E5), y the texel's identity (bits 8-31) and how many frames since it was seen (0-7),
// z its face's word, w its distance along the view.
// BXSS-T's and BXAA-T's kept pictures, last frame's (was) and this frame's (keep), in three: the colour and what it
// is (keepWord's x and y), the face's word (z) and its distance (w, BXSS-T's alone; BXAA-T doesn't keep it). 12 bytes a
// pixel written for BXAA-T, 16 for BXSS-T (16 for both in one image before), and each read takes only what it needs.
[[vk::binding(5, 1)]] Texture2D<uint2> was;
[[vk::binding(6, 1)]] [[vk::image_format("rg32ui")]] RWTexture2D<uint2> keep;
[[vk::binding(9, 1)]] Texture2D<uint> wasFace;
[[vk::binding(10, 1)]] [[vk::image_format("r32ui")]] RWTexture2D<uint> keepFace;
[[vk::binding(11, 1)]] Texture2D<uint> wasFar;
[[vk::binding(12, 1)]] [[vk::image_format("r32ui")]] RWTexture2D<uint> keepFar;
[[vk::binding(7, 1)]] StructuredBuffer<float4> rigFacesWas;
// The tiles: four indirect draws (4 words each: the plain ones', the rest's, the flat ones', the solid ones'), then from kTileList
// each one's tiles (x | y << 16), each with room for all of them.
[[vk::binding(8, 1)]] StructuredBuffer<uint> tiles;
[[vk::binding(8, 1)]] RWStructuredBuffer<uint> tilesOut;
static const int kTile = 16;  // pixels of the picture a side
static const uint kTileList = 16u;
int2 tileCount() { return (int2(u.size.xy) + kTile - 1) / kTile; }

struct Turn {  // output.slang's
  int quarters;
  int mode;
  float exposure;
  float power, saturation;
};
[[vk::push_constant]] ConstantBuffer<Turn> turn;

static const float kFace = 1.5;      // the scene's alpha from here up: a face with a word
static const float kFar = 1e30;
static const float kArtEps = 0.02;   // terrain.slang kFarEps: a near-black texel doesn't blow its light up
static const uint kCut = 0x8000000u, kGlass = 0x80000000u, kIndex = 0xFFFFFFFu;
static const float kSolidAlpha = 239.5 / 255.0;  // terrain.slang's

uint kindOf(uint code) { return kPlain ? 0u : kSolid ? min((code >> 28) & 7u, 4u) : (code >> 28) & 7u; }
// A word kPlain can't have: a kind past a block's rectangle, cut-out or glass, a lifting block.
static const uint kLifting = 0x800u;
bool plain(uint code) { return (code & (0xF0000000u | kCut | kLifting)) == 0u; }
// ... and that kSolid can.
bool solid(uint code) { const uint k = (code >> 28) & 7u; return k == 4u || (k < 4u && (code & kLifting) == 0u); }

// --- Where a ray meets a face, and the texel it's on ---

// A block face's tangent axes (terrain_mesh.cpp tangents).
float2 across(float3 p, uint d) { return d < 2u ? p.yz : d < 4u ? p.xz : p.xy; }
float along(float3 p, uint d) { return d < 2u ? p.x : d < 4u ? p.y : p.z; }

// A lifting block (terrain.slang vsMain): its middle and the share of its size left; p a point of it.
bool lifting(uint code) { return !kPlain && !kSolid && kindOf(code) < 4u && (code & kLifting) != 0u; }
float4 liftOf(uint code, float3 p) {
  if (!lifting(code)) return float4(0.0, 0.0, 0.0, 1.0);
  const uint d = (code >> 12) & 7u;
  const float s = (d & 1u) != 0u ? -0.02 : 0.02;
  const float3 in1 = p - (d < 2u ? float3(s, 0.0, 0.0) : d < 4u ? float3(0.0, s, 0.0) : float3(0.0, 0.0, s));
  const int3 cell = int3(floor(in1 / kBlockMetres + 0.5));
  return float4(float3(cell) * kBlockMetres, max(1.0 - liftAt(cell, u.lift.xyz), 1e-3));
}
float3 unlift(float3 p, float4 k) { return (p - k.xyz) / k.w + k.xyz; }

// A slope's plane: up it, its rise a metre.
float3 slopeOf(uint code) {
  const uint f = (code >> 18) & 3u;
  const float k = float((code >> 15) & 7u) / float(kGridCells);
  return float3(f == 0u ? k : f == 1u ? -k : 0.0, 0.0, f == 2u ? k : f == 3u ? -k : 0.0);
}
// A rig's face's pixels along its s and t (rig.slang rigFaceSize).
float2 rigSize(uint i) {
  const float4 px = rigFaces[6u * i + 3u];
  return max(round(max(abs(px.xz), abs(px.yw))), 1.0);
}
// A sprite's card (sprite.slang vsMain): its bottom left corner, its right and its up.
static const float kCardPixels = 32.0, kLean = 0.39269908;
void cardOf(uint i, out float3 corner, out float3 right, out float3 up) {
  const float h = u.card.x, size = kCardPixels / kPixelsPerMetre;
  right = float3(cos(h), 0.0, -sin(h));
  up = float3(0.0, cos(kLean), 0.0) + float3(-sin(h), 0.0, -cos(h)) * sin(kLean);
  corner = u.sprites[2u * min(i, 7u)].xyz - right * (0.5 * size) - up * ((kCardPixels - u.card.y) / kPixelsPerMetre);
}

// A face's normal (a slope's not of length 1, a leaf's at rest: for how its texels lie on the screen).
float3 normalOf(uint code) {
  const uint kind = kindOf(code), i = code & kIndex;
  if (kind == 3u) return float3(0.0, 1.0, 0.0) - slopeOf(code);
  if (kind == 5u) return rigFaces[6u * i + 4u].xyz;
  if (kind == 6u) return kLeafNormals[uint(floor(leafQuadA(i).w)) / 4u];
  if (kind == 7u) {
    float3 c, right, up;
    cardOf(i, c, right, up);
    return cross(right, up);
  }
  const uint d = kind == 4u ? uint(quads[4u * i].w & 7) : (code >> 12) & 7u;
  const float s = (d & 1u) != 0u ? -1.0 : 1.0;
  return d < 2u ? float3(s, 0.0, 0.0) : d < 4u ? float3(0.0, s, 0.0) : float3(0.0, 0.0, s);
}

// The texels a point of the face is at: a block's counted over the world, a model's too, a rig's, a leaf's and a
// sprite's on itself.
// k: its block's lift (liftOf).
float2 texelsAt(uint code, float3 p, float4 k) {
  const uint kind = kindOf(code), i = code & kIndex;
  if (kind < 4u) return across(unlift(p, k), kind == 3u ? 2u : (code >> 12) & 7u) / kTexelMetres + 0.5 * kTexels;
  if (kind == 4u) {
    const int axis = (quads[4u * i].w & 7) >> 1;
    return float2(p[(axis + 1) % 3], p[(axis + 2) % 3]) / kTexelMetres;
  }
  if (kind == 5u) {
    const float3 q = p - rigFaces[6u * i].xyz, s = rigFaces[6u * i + 1u].xyz, t = rigFaces[6u * i + 2u].xyz;
    return float2(dot(q, s) / dot(s, s), dot(q, t) / dot(t, t)) * rigSize(i);
  }
  if (kind == 6u) return leafUv((p - leafSway(p, u.dxWas.w)) / kTexelMetres, normalOf(code));  // (the sway is smooth: near enough)
  float3 c, right, up;
  cardOf(i, c, right, up);
  return float2(dot(p - c, right), dot(p - c, up)) * kPixelsPerMetre;
}

float2 texelsAt(uint code, float3 p) { return texelsAt(code, p, liftOf(code, p)); }

struct Meet {
  float t;        // along the ray, 0: it doesn't meet its plane
  float2 at;      // the texels it lands on (texelsAt)
  float2 lo, hi;  // the face's rectangle there
  float3 rest;    // a leaf's: where that is with no wind
  bool hit;       // inside the rectangle (and a slope's side's line)
};
Meet meetNone() {
  Meet m;
  m.t = 0.0;
  m.at = float2(0.0, 0.0);
  m.lo = float2(0.0, 0.0);
  m.hi = float2(0.0, 0.0);
  m.rest = float3(0.0, 0.0, 0.0);
  m.hit = false;
  return m;
}

// The ray from eye along r and the face; from: a point of it (its small pixel's: a block's plane and block).
Meet meet(uint code, float3 from, float3 eye, float3 r) {
  Meet m = meetNone();
  const uint kind = kindOf(code), i = code & kIndex;
  if (kind < 4u) {
    const uint d = kind == 3u ? 2u : (code >> 12) & 7u;
    const float4 k1 = float4(0.0, 0.0, 0.0, 1.0);
    if (lifting(code)) {  // met where it stands unlifted: the same distance along the ray
      const float4 k = liftOf(code, from);
      from = unlift(from, k);
      eye = unlift(eye, k);
      r /= k.w;
    }
    if (kind == 3u) {
      const float3 k = slopeOf(code);
      const float half = 0.5 * kGridMetres;
      const float c = round((from.y - dot(k, from)) / half) * half;
      m.t = (c + dot(k, eye) - eye.y) / (r.y - dot(k, r));
    } else {
      const float plane = round(along(from, d) / kTexelMetres) * kTexelMetres;  // on the texels' grid: the depth's rounding is gone
      m.t = (plane - along(eye, d)) / along(r, d);
    }
    if (!(m.t > 0.0)) return m;
    m.at = texelsAt(code, eye + r * m.t, k1);
    const float2 cell = floor(texelsAt(code, from, k1) / kTexels) * kTexels;
    float4 rect = float4(0.0, 0.0, 1.0, 1.0);
    if (kind != 3u)
      rect = float4(float((code >> 15) & 7u), float((code >> 21) & 7u), float((code >> 18) & 7u), float((code >> 24) & 7u)) / float(kGridCells);
    m.lo = cell + rect.xy * kTexels;
    m.hi = cell + rect.zw * kTexels;
    m.hit = all(m.at >= m.lo - 2e-3) && all(m.at <= m.hi + 2e-3);
    if (m.hit && (kind == 1u || kind == 2u)) {  // under its line; the level axis is b on x faces, a on z faces
      const float2 q = (m.at - m.lo) / (m.hi - m.lo);
      const float level = d < 2u ? q.y : q.x, high = d < 2u ? q.x : q.y;
      m.hit = high <= (kind == 1u ? level : 1.0 - level) + 1e-4;
    }
    return m;
  }
  if (kind == 4u) {
    const int4 q0 = quads[4u * i], q1 = quads[4u * i + 1u];
    const int dir = q0.w & 7, axis = dir >> 1, t1 = (axis + 1) % 3, t2 = (axis + 2) % 3;
    const bool down = (dir & 1) != 0;
    if ((r[axis] > 0.0) != down) return m;
    m.t = (float(down ? q0[axis] : q1[axis]) * kTexelMetres - eye[axis]) / r[axis];
    if (!(m.t > 0.0)) return m;
    m.lo = float2(float(q0[t1]), float(q0[t2]));
    m.hi = float2(float(q1[t1]), float(q1[t2]));
  } else if (kind == 6u) {
    const float4 a = leafQuadA(i);
    const float4 b = leafQuadB(i);
    const uint face = uint(floor(a.w)) / 4u;
    float3 rest[4];
    float3 p[4];
    for (uint k = 0u; k < 4u; ++k) {
      rest[k] = a.xyz + leafCorner(face, k, b.xy);
      p[k] = rest[k] + leafSway(rest[k], u.dxWas.w);
    }
    const float2 ra = leafUv(rest[0] / kTexelMetres, kLeafNormals[face]), rb = leafUv(rest[2] / kTexelMetres, kLeafNormals[face]);
    m.lo = min(ra, rb);
    m.hi = max(ra, rb);
    // Its two triangles, as they're drawn: (0, 1, 2) and (0, 2, 3).
    for (uint k = 1u; k < 3u; ++k) {
      const float3 e1 = p[k] - p[0], e2 = p[k + 1u] - p[0], h = cross(r, e2);
      const float det = dot(e1, h);
      if (abs(det) < 1e-9) continue;
      const float3 s = (eye - p[0]) / det, q = cross(s, e1);
      const float v = dot(s, h), w = dot(r, q), t = dot(e2, q);
      const bool inside = v >= -1e-3 && w >= -1e-3 && v + w <= 1.001;
      if (!(t > 0.0) || (m.t > 0.0 && !inside)) continue;
      m.t = t;
      m.rest = rest[0] + (rest[k] - rest[0]) * v + (rest[k + 1u] - rest[0]) * w;
      m.at = leafUv(m.rest / kTexelMetres, kLeafNormals[face]);
      m.hit = inside;
      if (inside) break;
    }
    return m;
  } else {
    float3 c, n;
    if (kind == 5u) {
      c = rigFaces[6u * i].xyz;
      n = rigFaces[6u * i + 4u].xyz;
      m.hi = rigSize(i);
    } else {
      float3 right, up;
      cardOf(i, c, right, up);
      n = cross(right, up);
      m.hi = float2(kCardPixels, kCardPixels);
    }
    const float facing = dot(r, n);
    if (facing >= 0.0) return m;
    m.t = dot(c - eye, n) / facing;
    if (!(m.t > 0.0)) return m;
  }
  m.at = texelsAt(code, eye + r * m.t);
  m.hit = all(m.at >= m.lo - 2e-3) && all(m.at <= m.hi + 2e-3);
  return m;
}

// --- A texel's art ---

// terrain.slang artPixel and artUv.
float2 artTurn(float2 ab, uint d) {
  switch (d) {
    case 0: return float2(1.0 - ab.y, 1.0 - ab.x);
    case 1: return float2(ab.y, 1.0 - ab.x);
    case 2: return ab;
    case 3: case 4: return float2(ab.x, 1.0 - ab.y);
    default: return float2(1.0 - ab.x, 1.0 - ab.y);
  }
}
float2 artTurnGrad(float2 g, uint d) {
  switch (d) {
    case 0: return float2(-g.y, -g.x);
    case 1: return float2(g.y, -g.x);
    case 2: return g;
    case 3: case 4: return float2(g.x, -g.y);
    default: return -g;
  }
}

// The art of the texel at `at`, its alpha 0 where there's none. rest: a leaf's (Meet).
float4 artAt(uint code, float2 at, float3 rest) {
  const uint kind = kindOf(code), i = code & kIndex;
  if (kind < 4u) {
    const float2 ab = (floor(at) + 0.5) / kTexels;
    float4 c = art.Load(int4(int2(artTurn(ab - floor(ab), (code >> 12) & 7u) * kTexels), int(code & 0x7FFu), 0));
    if ((code & kGlass) != 0u) c.a = (c.a >= kSolidAlpha) == ((code & kCut) != 0u) ? 1.0 : 0.0;
    else if ((code & kCut) == 0u) c.a = 1.0;
    return c;
  }
  if (kind == 4u) {  // model.slang modelPixel
    const int4 q0 = quads[4u * i], q1 = quads[4u * i + 1u], q2 = quads[4u * i + 2u], q3 = quads[4u * i + 3u];
    const int dir = q0.w & 7, axis = dir >> 1;
    int3 m = int3(0, 0, 0);
    m[axis] = (dir & 1) != 0 ? q0[axis] : q1[axis] - 1;
    m[(axis + 1) % 3] = int(floor(at.x));
    m[(axis + 2) % 3] = int(floor(at.y));
    int2 px = int2(q2.y + q2.z * m[q2.x], q3.x + q3.y * m[q2.w]);
    const int wrap = (q1.w >> 24) & 255;
    if (wrap > 0) px = ((px % wrap) + wrap) % wrap;
    const int frames = q1.w & 255, frameH = (q1.w >> 8) & 0xFFFF, frameMs = q0.w >> 4;
    if (frames > 1 && frameMs > 0) px.y += (int(u.dxWas.w * 1000.0 / float(frameMs)) % frames) * frameH;
    return atlas.Load(int4(q3.zw + px, 0, 0));
  }
  if (kind == 5u) {  // rig.slang fsMain
    const float4 f3 = rigFaces[6u * i + 3u];
    const float2 size = rigSize(i);
    const float2 st = (clamp(floor(at), float2(0.0, 0.0), size - 1.0) + 0.5) / size;
    const float2 px = float2(rigFaces[6u * i + 1u].w, rigFaces[6u * i + 2u].w) + f3.xy * st.x + f3.zw * st.y;
    return skins.Load(int4(int2(floor(px)), int(rigFaces[6u * i].w), 0));
  }
  if (kind == 6u) {
    const uint w = uint(floor(leafQuadA(i).w));
    const int level = leafTexel(rest, kLeafNormals[w / 4u]);
    return level < 0 ? float4(0.0, 0.0, 0.0, 0.0) : float4(leafCubes[4 + int(w % 4u) * 4 + level].rgb, 1.0);
  }
  const float4 f = u.sprites[2u * min(i, 7u) + 1u];
  const int most = int(kCardPixels) - 1;
  const int2 px = clamp(int2(int(floor(at.x)), most - int(floor(at.y))), int2(0, 0), int2(most, most));
  return sheets.Load(int4(int2(int(f.y), int(f.z)) * int(kCardPixels) + px, int(f.x), 0));
}
// Whether it may have holes a ray goes through.
bool holed(uint code) { return !kPlain && (kindOf(code) >= 4u || (code & (kCut | kGlass)) != 0u); }

// The texels' steps a pixel of the picture right and down, where ray r meets the face at distance t, at p (from: a point of it).
void texelSteps(uint code, float3 from, float3 p, float3 r, float t, out float2 gx, out float2 gy) {
  const float3 px = u.dx.xyz * (2.0 / u.size.x), py = u.dy.xyz * (2.0 / u.size.y);
  if (kindOf(code) < 3u) {  // most of the picture
    const uint d = (code >> 12) & 7u;
    const float over = 1.0 / along(r, d), each = t / (kTexelMetres * liftOf(code, from).w);
    gx = across(px - r * (along(px, d) * over), d) * each;
    gy = across(py - r * (along(py, d) * over), d) * each;
    return;
  }
  const float3 n = normalOf(code);
  const float rn = dot(r, n);
  if (kindOf(code) == 6u) {
    // A leaf's: its texels are its place at rest (leafUv, linear), so the steps are the moves themselves; the sway is
    // smooth, the same over a pixel (texelsAt three times took it at each of three points a pixel apart).
    gx = leafUv((px - r * (dot(px, n) / rn)) * (t / kTexelMetres), n);
    gy = leafUv((py - r * (dot(py, n) / rn)) * (t / kTexelMetres), n);
    return;
  }
  const float4 k = liftOf(code, from);
  const float2 at = texelsAt(code, p, k);
  gx = texelsAt(code, p + (px - r * (dot(px, n) / rn)) * t, k) - at;
  gy = texelsAt(code, p + (py - r * (dot(py, n) / rn)) * t, k) - at;
}

// The art as a picture with those steps has it (terrain.slang artFiltered): the texel's own, a block's far off its mips.
float3 artSeen(uint code, float2 at, float3 rest, float2 gx, float2 gy) {
  const float3 own = artAt(code, at, rest).rgb;
  if (kindOf(code) >= 4u) return own;
  const float k = smoothstep(0.75, 1.5, max(length(gx), length(gy)));
  if (k <= 0.0) return own;
  const uint d = (code >> 12) & 7u;
  const float2 ab = at / kTexels;
  return lerp(own, art.SampleGrad(float3(artTurn(ab - floor(ab), d), float(code & 0x7FFu)), artTurnGrad(gx / kTexels, d),
                                  artTurnGrad(gy / kTexels, d)).rgb, k);
}

// --- The history's words ---

uint packE5(float3 c) {  // RGB9E5
  c = clamp(c, float3(0.0, 0.0, 0.0), float3(65408.0, 65408.0, 65408.0));
  const float top = max(max(c.r, c.g), max(c.b, 1.6e-5));
  int e = max(-16, int(floor(log2(top)))) + 16;
  float scale = exp2(float(24 - e));
  if (floor(top * scale + 0.5) >= 512.0) {
    ++e;
    scale *= 0.5;
  }
  const uint3 m = uint3(floor(c * scale + 0.5));
  return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
float3 unpackE5(uint w) { return float3(float(w & 511u), float((w >> 9) & 511u), float((w >> 18) & 511u)) * exp2(float(int(w >> 27)) - 24.0); }

// A texel's identity, the same in every frame that shows it (24 bits, 0 for none).
uint texelId(uint code, float3 from, float2 at) {
  const int2 t = int2(floor(at));
  const uint kind = kindOf(code);
  uint plane = 0u;
  if (kind == 3u) plane = uint(int(round(2.0 * (from.y - dot(slopeOf(code), from)) / kGridMetres)));
  else if (kind < 4u) plane = uint(int(round(along(from, (code >> 12) & 7u) / kTexelMetres)));
  const uint face = kind < 4u ? code & 0xF0007FFFu : code;  // (not its rectangle: the next block's is the same texel's)
  uint h = mix32(face * 0x9E3779B1u ^ plane);
  h = mix32(h ^ uint(t.x));
  h = mix32(h + uint(t.y) * 0x85EBCA77u);
  return max(h >> 8, 1u);
}

// --- One sample of the picture ---

static const uint kExact = 0u, kBorrowed = 1u, kNothing = 2u, kOther = 3u, kKept = 4u;
struct Sample {
  float3 colour;
  uint how;
  uint code;      // the face it's on (0 none)
  float t;        // the distance to it
  float3 from;    // a point of it
  // Smoothing: what's across the nearest edge and how much of the pixel it takes, then across its texel's side on the
  // other axis (else a line of texels is dotted where the sides of each are nearer than the line's).
  float3 next, next2;
  float nextW, next2W;
  uint id, age;   // the history's
};

// Where a world point was in last frame's picture (0..1), -1 off it.
float2 wasAt(float3 p) {
  const float4 q = float4(p, 1.0);
  const float w = dot(u.rowWas3, q);
  if (w <= 1e-4) return float2(-1.0, -1.0);
  const float2 uv = float2(dot(u.rowWas0, q), dot(u.rowWas1, q)) / w * 0.5 + 0.5;
  return all(uv >= 0.0) && all(uv < 1.0) ? uv : float2(-1.0, -1.0);
}
// ... and where the face's point now at p was: a rig's face moves, a leaf sways.
float3 placeWas(uint code, float3 p, float2 at) {
  const uint i = code & kIndex;
  if (kindOf(code) == 5u) {
    const float2 st = at / rigSize(i);
    return rigFacesWas[6u * i].xyz + rigFacesWas[6u * i + 1u].xyz * st.x + rigFacesWas[6u * i + 2u].xyz * st.y;
  }
  if (kindOf(code) == 6u) return p - leafSway(p, u.dxWas.w) + leafSway(p, u.d0Was.w);
  return p;
}
bool hasWas(uint code) { return kindOf(code) < 7u && !lifting(code) && (kindOf(code) != 5u || u.dyWas.w > 0.5); }

// The texel `id` as it was last shown round uv of last frame's picture; its frames unseen, 255 when it isn't there.
uint keptTexel(float2 uv, uint id, out float3 colour) {
  colour = float3(0.0, 0.0, 0.0);
  const float2 at = uv * u.size.xy - 0.5;
  const int2 base = int2(floor(at)), last = int2(u.size.xy) - 1;
  const float2 f = at - floor(at);
  const int2 first = int2(f.x >= 0.5 ? 1 : 0, f.y >= 0.5 ? 1 : 0);  // the nearest of the four first
  uint best = 255u;
  for (int k = 0; k < 4; ++k) {
    const uint2 h = was.Load(int3(clamp(base + (first ^ int2(k & 1, k >> 1)), int2(0, 0), last), 0));
    if ((h.y >> 8) != id || (h.y & 255u) >= best) continue;
    best = h.y & 255u;
    colour = unpackE5(h.x);
    if (best == 0u) break;
  }
  return best;
}

// The four small pixels a sample reads: square round it, or (centred on one) those beside that one.
int2 besideOf(int i, bool centred) {
  return centred ? int2(i == 0 ? -1 : i == 1 ? 1 : 0, i == 2 ? -1 : i == 3 ? 1 : 0) : int2(i & 1, i >> 1);
}

// Over the screen, the least move that takes `away` texels, with the texels' steps gx, gy a pixel.
float2 moveFor(float2 away, float2 gx, float2 gy) {
  const float2 sx = float2(gx.x, gy.x), sy = float2(gx.y, gy.y);  // each texel axis over the screen
  const float2 mx = sx * (away.x / max(dot(sx, sx), 1e-12)), my = sy * (away.y / max(dot(sy, sy), 1e-12));
  return dot(mx, mx) > dot(my, my) ? mx : my;
}
// From `at`, to the nearest side of its texel: across one axis, the nearer on the screen.
float2 toSide(float2 at, float2 gx, float2 gy, out bool x) {
  const float2 q = at - floor(at);
  const float2 side = float2(q.x < 0.5 ? -max(q.x, 1e-4) : 1.0 - q.x, q.y < 0.5 ? -max(q.y, 1e-4) : 1.0 - q.y);
  x = abs(side.x) * length(float2(gx.y, gy.y)) < abs(side.y) * length(float2(gx.x, gy.x));
  return x ? float2(side.x, 0.0) : float2(0.0, side.y);
}

// A leaf's place at rest, `away` texels over its face (leafUv's axes).
float3 leafAlong(float3 rest, float3 n, float2 away) {
  const float3 an = abs(n);
  const float2 m = away * kTexelMetres;
  return rest + (an.x > 0.5 ? float3(0.0, m.y, m.x) : an.y > 0.5 ? float3(m.x, 0.0, m.y) : float3(m.x, m.y, 0.0));
}
// The other axis's side, as toSide's.
float2 otherSide(float2 at, bool x) {
  const float2 q = at - floor(at);
  return x ? float2(0.0, q.y < 0.5 ? -max(q.y, 1e-4) : 1.0 - q.y) : float2(q.x < 0.5 ? -max(q.x, 1e-4) : 1.0 - q.x, 0.0);
}

Sample sampleAt(float2 uv) {
  Sample s;
  s.colour = float3(0.0, 0.0, 0.0);
  s.how = kOther;
  s.code = 0u;
  s.t = 0.0;
  s.from = float3(0.0, 0.0, 0.0);
  s.next = float3(0.0, 0.0, 0.0);
  s.next2 = float3(0.0, 0.0, 0.0);
  s.nextW = 0.0;
  s.next2W = 0.0;
  s.id = 0u;
  s.age = 255u;
  const float2 size = u.size.zw, inv = 1.0 / size, more = u.size.xy * inv;
  const float2 shift = float2(u.dx.w, u.dy.w);
  const float2 at = uv * size - 0.5 - shift;
  const float2 ndc = uv * 2.0 - 1.0;
  const float3 eye = u.eye.xyz, r = u.d0.xyz + u.dx.xyz * ndc.x + u.dy.xyz * ndc.y;
  const bool smooths = u.look.x > 0.0 || u.look.y > 0.0;

  // The small pixels. On one's centre (every pixel at the full size) that one's is the answer, and the four are
  // those beside it, for the edges.
  const int2 last = int2(size) - 1;
  const bool centred = all(abs(at - round(at)) < 0.002);
  const int2 base = centred ? int2(round(at)) : clamp(int2(floor(at)), int2(0, 0), last - 1);
  const float2 f = at - float2(base);
  const int near = (f.x >= 0.5 ? 1 : 0) + (f.y >= 0.5 ? 2 : 0);
  float4 alphas = float4(0.0, 0.0, 0.0, 0.0);
  uint4 word = uint4(0u, 0u, 0u, 0u);
  float4 view = float4(1.0, 1.0, 1.0, 1.0);  // each one's 1 / its distance along the view
  uint myCode = 0u;
  float myView = 0.0;
  bool isOther;
  if (centred) {
    const float4 mine = scene.Load(int3(base, 0));
    myCode = mine.a < kFace ? 0u : codes.Load(int3(base, 0));
    myView = u.eye.w * depth.Load(int3(base, 0)) + u.d0.w;
    isOther = myCode == 0u;
    s.colour = mine.rgb;
    if (!smooths && !kTemporal) {  // nothing to smooth: what it saw
      s.how = isOther ? kOther : kExact;
      return s;
    }
    if (smooths) {
      [unroll] for (int i = 0; i < 4; ++i) {
        const int2 q = clamp(base + besideOf(i, true), int2(0, 0), last);
        word[i] = codes.Load(int3(q, 0));
        alphas[i] = scene.Load(int3(q, 0)).a;
        view[i] = u.eye.w * depth.Load(int3(q, 0)) + u.d0.w;
      }
    }
  } else {
    // In the order (0,0) (1,0) (0,1) (1,1): a gather gives them as w z x y.
    const float2 mid = (float2(base) + 1.0) * inv;
    alphas = scene.GatherAlpha(mid).wzxy;
    word = codes.Gather(near4, mid).wzxy;
    view = u.eye.w * depth.Gather(near4, mid).wzxy + u.d0.w;
    isOther = alphas[near] < kFace || word[near] == 0u;
  }
  bool4 isFace;
  [unroll] for (int i = 0; i < 4; ++i) isFace[i] = alphas[i] >= kFace && word[i] != 0u;
  const float2 c0 = (float2(base) + 0.5 + shift) * inv * 2.0 - 1.0, step = 2.0 * inv;  // the small pixels' ndc

  // --- Which face this pixel's ray meets first ---
  float bestT = kFar, bestOff = kFar, missPx = 0.5;
  int best = -1;
  uint bestCode = 0u;
  Meet bestM = meetNone();
  float2 bestTexel = float2(0.0, 0.0);  // where its small pixel is on it
  float3 bestFrom = float3(0.0, 0.0, 0.0);
  int missOf = -1;                      // the small pixel on a nearer face that ends just short of this pixel
  if (centred && !isOther) {
    bestFrom = eye + r / myView;
    bestCode = myCode;
    bestT = 1.0 / myView;
    bestM = meet(myCode, bestFrom, eye, r);
    bestOff = 0.0;
    bestTexel = bestM.at;
  }
  // Most of the picture: all four see one solid block face, on one plane (where 1 / distance is linear over the
  // screen), and so does this pixel.
  bool one = false;
  if (!centred && all(isFace) && all(word == word.xxxx) && plain(word.x)) {
    const uint d = (word.x >> 12) & 7u;
    const float4 nx = c0.x + float4(0.0, step.x, 0.0, step.x), ny = c0.y + float4(0.0, 0.0, step.y, step.y);
    const float e = along(eye, d);
    const float4 rn = along(u.d0.xyz, d) + along(u.dx.xyz, d) * nx + along(u.dy.xyz, d) * ny;
    const float plane = round((e + rn[near] / view[near]) / kTexelMetres) * kTexelMetres;
    const float4 t4 = (plane - e) / rn;
    const float t = (plane - e) / along(r, d);
    const float2 here = across(eye + r * t, d) / kTexelMetres + 0.5 * kTexels, cell = floor(here / kTexels) * kTexels;
    const uint w = word.x;
    const float per = kTexels / float(kGridCells);
    const float2 lo = cell + float2(float((w >> 15) & 7u), float((w >> 21) & 7u)) * per, hi = cell + float2(float((w >> 18) & 7u), float((w >> 24) & 7u)) * per;
    one = all(abs(t4 * view - 1.0) < 2e-4) && all(here >= lo) && all(here <= hi);
    if (one) {
      // The small pixel on its texel, the nearest if it is, else the closest to it.
      const float2 q0 = across(eye, d) / kTexelMetres + 0.5 * kTexels, g0 = across(u.d0.xyz, d) / kTexelMetres;
      const float2 gx = across(u.dx.xyz, d) / kTexelMetres, gy = across(u.dy.xyz, d) / kTexelMetres;
      const float4 pa = q0.x + (g0.x + gx.x * nx + gy.x * ny) * t4, pb = q0.y + (g0.y + gx.y * nx + gy.y * ny) * t4;
      const float4 off = abs(floor(pa) - floor(here.x)) + abs(floor(pb) - floor(here.y));
      best = near;
      [unroll] for (int i = 0; i < 4; ++i) {
        if (off[i] < off[best]) best = i;
      }
      bestOff = off[best];
      bestT = t;
      bestCode = w;
      bestM.t = t;
      bestM.at = here;
      bestM.lo = lo;
      bestM.hi = hi;
      bestM.hit = true;
      bestTexel = float2(pa[best], pb[best]);
      bestFrom = eye + r * t;
    }
  }
  [loop] for (int i = 0; i < 4 && !one; ++i) {
    if (!isFace[i]) continue;
    const uint code = word[i];
    // The same model, rig, leaf or sprite face again: centred, there's nothing to learn from it (below).
    if (centred && code == bestCode && kindOf(code) >= 4u) continue;
    const float2 cn = c0 + step * float2(besideOf(i, centred));
    const float3 from = eye + (u.d0.xyz + u.dx.xyz * cn.x + u.dy.xyz * cn.y) / view[i];
    const float2 texel = texelsAt(code, from);
    if (code == bestCode && (kindOf(code) >= 4u || (all(floor(texel / kTexels) == floor(bestTexel / kTexels)) &&
                                                    abs(dot(from - bestFrom, normalOf(code))) < 0.5 * kTexelMetres))) {
      // The same face again (a block's: the same block's): only whether it's nearer its texel.
      const float2 off = abs(floor(texel) - floor(bestM.at));
      if (!centred && (off.x + off.y < bestOff || (off.x + off.y == bestOff && i == near))) {
        bestOff = off.x + off.y;
        best = i;
        bestTexel = texel;
        bestFrom = from;
      }
      continue;
    }
    const Meet m = meet(code, from, eye, r);
    if (!(m.t > 0.0) || m.t > bestT * 1.00001) continue;
    if (centred && (!smooths || m.t > bestT * 0.999)) continue;  // (centred, only a nearer face's end counts: below)
    const bool open = m.hit && holed(code) && any(floor(m.at) != floor(texel)) && artAt(code, m.at, m.rest).a < 0.5;
    if (!m.hit || open) {
      // Nearer than what's here, and not here: does it end inside this pixel?
      if (!smooths || m.t > bestT * 0.999) continue;
      float2 gx, gy;
      texelSteps(code, from, eye + r * m.t, r, m.t, gx, gy);
      bool x;
      const float2 mv = moveFor(open ? toSide(m.at, gx, gy, x) : clamp(m.at, m.lo, m.hi) - m.at, gx, gy);
      const float px = length(mv);
      if (px > 0.0 && px < missPx) {
        missPx = px;
        missOf = i;
      }
      continue;
    }
    if (centred) continue;  // (what's here is known: only what ends beside it counts)
    const float2 off = abs(floor(m.at) - floor(texel));
    if (m.t >= bestT * 0.99999 && off.x + off.y >= bestOff) continue;
    best = i;
    bestT = m.t;
    bestM = m;
    bestOff = off.x + off.y;
    bestCode = code;
    bestTexel = texel;
    bestFrom = from;
  }

  // --- BXSS-T: a face last frame's picture showed here that none of the four did ---
  bool kept = false;
  const bool history = kTemporal && u.eyeWas.w > 0.5 && any(u.size.xy != u.size.zw);  // (BXAA-T keeps its own: bxaaT)
  if (history && !centred) {
    // Where what's here was: through the nearest small pixel's distance.
    const float2 uvWas = wasAt(eye + r * (bestT < kFar ? bestT : 1.0 / max(view[near], 1e-6)));
    if (uvWas.x >= 0.0) {
      const int2 q = int2(uvWas * u.size.xy);
      const uint4 h = uint4(was.Load(int3(q, 0)), wasFace.Load(int3(q, 0)), 0u);
      const uint kind = kindOf(h.z);
      bool known = h.z == 0u || h.z == bestCode || (h.y & 255u) >= uint(u.look.w) || !hasWas(h.z) || (kPlain && !plain(h.z)) || (kSolid && !solid(h.z));
      if (kind >= 4u) known = known || any(word == uint4(h.z, h.z, h.z, h.z));
      if (!known) {
        const float2 n = (float2(q) + 0.5) / u.size.xy * 2.0 - 1.0;
        const float3 from = u.eyeWas.xyz + (u.d0Was.xyz + u.dxWas.xyz * n.x + u.dyWas.xyz * n.y) * asfloat(wasFar.Load(int3(q, 0)));
        const Meet m = meet(h.z, from, eye, r);
        if (m.hit && m.t < bestT * 0.999 && (!holed(h.z) || artAt(h.z, m.at, m.rest).a >= 0.5)) {
          // It's still there unless one of the four looks through where it should be.
          bool gone = false;
          [loop] for (int i = 0; i < 4; ++i) {
            const float2 cn = c0 + step * float2(besideOf(i, false));
            const Meet mi = meet(h.z, from, eye, u.d0.xyz + u.dx.xyz * cn.x + u.dy.xyz * cn.y);
            gone = mi.hit && mi.t * view[i] < 0.998 && (!holed(h.z) || artAt(h.z, mi.at, mi.rest).a >= 0.5);
            if (gone) break;
          }
          if (!gone) {
            kept = true;
            bestT = m.t;
            bestM = m;
            bestCode = h.z;
            bestFrom = from;
            missPx = 0.5;
          }
        }
      }
    }
  }

  // --- Not a face: something with no word is here, unless a face is clearly in front of it ---
  const float nearView = centred ? myView : view[near];
  if (bestT >= kFar || (isOther && bestT * nearView > 0.995)) {
    s.how = kOther;
    s.t = 1.0 / max(nearView, 1e-6);
    if (missOf >= 0 && missPx < 0.5 * max(u.look.x, u.look.y)) {
      s.next = scene.Load(int3(clamp(base + besideOf(missOf, centred), int2(0, 0), last), 0)).rgb;
      s.nextW = 0.5 - missPx / max(u.look.x, u.look.y);
    }
    if (centred) return s;
    if (all(isFace)) {  // a face smaller than a small pixel: the nearest's own
      s.how = kNothing;
      s.colour = scene.Load(int3(base + besideOf(near, false), 0)).rgb;
      return s;
    }
    // Between those of the four that aren't faces, over a pixel of the picture, not a small one, so an edge stays
    // as sharp as the picture can show it.
    const float2 sharp = saturate((f - 0.5) * more + 0.5);
    float3 other = float3(0.0, 0.0, 0.0), lo = float3(kFar, kFar, kFar), hi = float3(0.0, 0.0, 0.0);
    float total = 0.0;
    [unroll] for (int i = 0; i < 4; ++i) {
      if (isFace[i]) continue;
      const float k = ((i & 1) == 1 ? sharp.x : 1.0 - sharp.x) * ((i >> 1) == 1 ? sharp.y : 1.0 - sharp.y) + 1e-4;
      const float3 c = scene.Load(int3(base + besideOf(i, false), 0)).rgb;
      other += c * k;
      lo = min(lo, c);
      hi = max(hi, c);
      total += k;
    }
    s.colour = other / total;
    if (history) {
      // No texel to know it by: while it stands still, eased over the frames, within what the four saw; moving, as it is
      // (eased, it would smear).
      const float2 uvWas = wasAt(eye + r * s.t);
      if (uvWas.x >= 0.0) {
        const int2 q = int2(uvWas * u.size.xy);
        const uint2 h = was.Load(int3(q, 0));
        if (wasFace.Load(int3(q, 0)) == 0u && h.y != 0u) s.colour = lerp(clamp(unpackE5(h.x), lo, hi), s.colour, lerp(0.15, 1.0, saturate(4.0 * length((uvWas - uv) * u.size.xy))));
      }
    }
    return s;
  }

  // --- Its texel's colour ---
  s.code = bestCode;
  s.t = bestT;
  s.from = bestFrom;
  const float3 p = eye + r * bestT;
  float2 gx, gy;
  texelSteps(bestCode, bestFrom, p, r, bestT, gx, gy);
  if (kTemporal) s.id = texelId(bestCode, bestFrom, bestM.at);
  if (centred) {
    s.how = kExact;
    s.age = 0u;
  } else {
    // The small draw's art, far off, is filtered by its pixels' size: its light on this picture's.
    const float2 sx = gx * more.x, sy = gy * more.y;
    float3 seen = float3(0.0, 0.0, 0.0);
    if (!kept) seen = scene.Load(int3(base + besideOf(best, false), 0)).rgb;
    if (!kept && bestOff == 0.0) {
      s.how = kExact;
      s.age = 0u;
      s.colour = seen;
      if (kindOf(bestCode) < 4u && max(dot(sx, sx), dot(sy, sy)) > 0.5625)
        s.colour = seen * (artSeen(bestCode, bestM.at, bestM.rest, gx, gy) + kArtEps) / (artSeen(bestCode, bestTexel, bestM.rest, sx, sy) + kArtEps);
    } else {
      const float3 mineArt = artSeen(bestCode, bestM.at, bestM.rest, gx, gy) + kArtEps;
      float3 light = float3(0.0, 0.0, 0.0);
      if (kept) {
        s.how = kNothing;
        s.colour = scene.Load(int3(base + besideOf(near, false), 0)).rgb;
      } else {
        // (a leaf's small pixel, where it is with no wind: near enough)
        float3 rest = bestM.rest;
        if (kindOf(bestCode) == 6u) rest = bestFrom - leafSway(bestFrom, u.dxWas.w);
        const float4 a = artAt(bestCode, bestTexel, rest);
        light = seen / ((kindOf(bestCode) >= 4u ? a.rgb : artSeen(bestCode, bestTexel, rest, sx, sy)) + kArtEps);
        if (kindOf(bestCode) == 6u && a.a < 0.5) light = seen / mineArt;  // (it missed: its colour)
        s.how = kBorrowed;
        s.colour = light * mineArt;
      }
      if (history && hasWas(bestCode)) {
        const float2 uvWas = wasAt(placeWas(bestCode, p, bestM.at));
        float3 c = float3(0.0, 0.0, 0.0);
        uint age = 255u;
        if (uvWas.x >= 0.0) age = keptTexel(uvWas, s.id, c);
        if (age < uint(u.look.w)) {
          if (!kept) {
            // Its light then, held to the light this frame's pixels have on this face (a shadow gone over it since).
            float3 lo = light, hi = light;
            if (kindOf(bestCode) != 6u) {
              [loop] for (int i = 0; i < 4; ++i) {
                if (i == best || !isFace[i] || word[i] != bestCode) continue;
                const float2 cn = c0 + step * float2(besideOf(i, false));
                const float3 from = eye + (u.d0.xyz + u.dx.xyz * cn.x + u.dy.xyz * cn.y) / view[i];
                if (kindOf(bestCode) < 4u && abs(dot(from - bestFrom, normalOf(bestCode))) > 0.5 * kTexelMetres) continue;
                const float3 l = scene.Load(int3(base + besideOf(i, false), 0)).rgb /
                                 (artSeen(bestCode, texelsAt(bestCode, from), bestM.rest, sx, sy) + kArtEps);
                lo = min(lo, l);
                hi = max(hi, l);
              }
            }
            c = clamp(c / mineArt, lo * 0.8, hi * 1.25) * mineArt;
          }
          s.how = kKept;
          s.colour = c;
          s.age = age + 1u;
        }
      }
    }
  }

  // --- What's across the nearest edge to the pixel's middle ---
  if (smooths) {
    bool x;
    const float2 side = toSide(bestM.at, gx, gy, x), mv = moveFor(side, gx, gy);
    const float edgeAt = length(mv), most = max(u.look.x, u.look.y);
    // This texel's light (its colour over its art), worked out only where a texel edge is near enough to need it.
    float3 light = float3(0.0, 0.0, 0.0);
    bool lit = false;
    const float line = x ? round(bestM.at.x) : round(bestM.at.y);
    bool inside = x ? line > bestM.lo.x + 0.5 && line < bestM.hi.x - 0.5 : line > bestM.lo.y + 0.5 && line < bestM.hi.y - 0.5;
    if (missOf >= 0 && missPx < 0.5 * most && (missPx < edgeAt || inside)) {  // a nearer face's end before this one's texels'
      s.next = scene.Load(int3(clamp(base + besideOf(missOf, centred), int2(0, 0), last), 0)).rgb;
      s.nextW = 0.5 - missPx / most;
    } else if (edgeAt < 0.5 * most) {
      const float2 beyond = floor(bestM.at) + 0.5 + float2(side.x != 0.0 ? sign(side.x) : 0.0, side.y != 0.0 ? sign(side.y) : 0.0);
      const float3 restThere = kindOf(bestCode) == 6u ? leafAlong(bestM.rest, kLeafNormals[uint(floor(leafQuadA(bestCode & kIndex).w)) / 4u], beyond - floor(bestM.at) - 0.5)
                                                      : bestM.rest;
      float4 artBeyond = float4(-1.0, -1.0, -1.0, -1.0);  // (a model's, rig's, leaf's or sprite's: artSeen is its art)
      if (inside && holed(bestCode)) {
        artBeyond = artAt(bestCode, beyond, restThere);
        inside = artBeyond.a >= 0.5;  // a hole across it is the face's end
      }
      bool onPlane = true;  // an edge between texels: this plane goes on, as far as the four say
      if (!inside) {
        // The face's end: the small pixel nearest to just across it that's on something else.
        const float2 way = mv / max(edgeAt, 1e-6), there = f + way * (edgeAt + 0.25) / more;
        int to = -1;
        float nearest = kFar;
        const bool flatKind = kindOf(bestCode) < 3u;
        [unroll] for (int i = 0; i < 4; ++i) {
          const float2 q = float2(besideOf(i, centred));
          if (dot(q - f, way) <= 0.0 || (word[i] == bestCode && !flatKind && isFace[i])) continue;
          bool same = false;
          if (flatKind && isFace[i] && kindOf(word[i]) < 3u && ((word[i] ^ bestCode) & 0x7000u) == 0u) {
            const float2 cn = c0 + step * q;
            const uint d = (bestCode >> 12) & 7u;
            same = abs(along(eye + (u.d0.xyz + u.dx.xyz * cn.x + u.dy.xyz * cn.y) / view[i] - bestFrom, d)) < 0.5 * kTexelMetres;
            if (same && word[i] == bestCode) continue;
          }
          const float far = dot(q - there, q - there);
          if (far < nearest) {
            nearest = far;
            to = i;
            onPlane = same;
          }
        }
        if (to >= 0 && (!onPlane || u.look.x > 0.0)) {
          s.next = scene.Load(int3(clamp(base + besideOf(to, centred), int2(0, 0), last), 0)).rgb;
          const float w = onPlane ? u.look.x : most;
          s.nextW = edgeAt < 0.5 * w ? 0.5 - edgeAt / w : 0.0;
        } else onPlane = to < 0 && flatKind;
        inside = to < 0;
      }
      if (inside && onPlane && edgeAt < 0.5 * u.look.x) {
        if (!lit) {
          light = s.colour / (artSeen(bestCode, bestM.at, bestM.rest, gx, gy) + kArtEps);
          lit = true;
        }
        s.next = light * ((kindOf(bestCode) >= 4u && artBeyond.a >= 0.0 ? artBeyond.rgb : artSeen(bestCode, beyond, restThere, gx, gy)) + kArtEps);
        s.nextW = 0.5 - edgeAt / u.look.x;
      }
    }
    if (u.look.x > 0.0 && !holed(bestCode)) {
      const float2 o = otherSide(bestM.at, x), on = round(bestM.at + o);
      const float at2 = length(moveFor(o, gx, gy));
      if (at2 < 0.5 * u.look.x && (x ? on.y > bestM.lo.y + 0.5 && on.y < bestM.hi.y - 0.5 : on.x > bestM.lo.x + 0.5 && on.x < bestM.hi.x - 0.5)) {
        if (!lit) {
          light = s.colour / (artSeen(bestCode, bestM.at, bestM.rest, gx, gy) + kArtEps);
          lit = true;
        }
        s.next2 = light * (artSeen(bestCode, floor(bestM.at) + 0.5 + sign(o), bestM.rest, gx, gy) + kArtEps);
        s.next2W = 0.5 - at2 / u.look.x;
      }
    }
  }
  return s;
}

// Whole faces of one word, the word's plane: 1 / distance is linear over the screen on it.
bool whole(uint w) { return plain(w) && w != 0u && ((w >> 15) & 0xFFFu) == (uint(kGridCells) << 3 | uint(kGridCells) << 9); }
float planeOf(uint d, float2 n, float view) {
  return round((along(u.eye.xyz, d) + along(u.d0.xyz + u.dx.xyz * n.x + u.dy.xyz * n.y, d) / view) / kTexelMetres) * kTexelMetres;
}

// sampleAt where every small pixel round the tile saw one plane of whole faces (tilesMain).
Sample flatAt(float2 uv) {
  Sample s;
  s.how = kExact;
  s.next = float3(0.0, 0.0, 0.0);
  s.next2 = float3(0.0, 0.0, 0.0);
  s.nextW = 0.0;
  s.next2W = 0.0;
  s.id = 0u;
  s.age = 0u;
  const float2 size = u.size.zw, inv = 1.0 / size, more = u.size.xy * inv;
  const float2 shift = float2(u.dx.w, u.dy.w);
  const float2 at = uv * size - 0.5 - shift, ndc = uv * 2.0 - 1.0;
  const int2 last = int2(size) - 1;
  const bool centred = all(abs(at - round(at)) < 0.002);
  const int2 base = centred ? clamp(int2(round(at)), int2(0, 0), last) : clamp(int2(floor(at)), int2(0, 0), last - 1);
  const float2 f = at - float2(base);
  const int near = centred ? 0 : (f.x >= 0.5 ? 1 : 0) + (f.y >= 0.5 ? 2 : 0);
  const int2 nearAt = base + int2(near & 1, near >> 1);
  const uint w = codes.Load(int3(nearAt, 0)), d = (w >> 12) & 7u;
  s.code = w;
  s.colour = scene.Load(int3(nearAt, 0)).rgb;
  const float2 c0 = (float2(base) + 0.5 + shift) * inv * 2.0 - 1.0, step = 2.0 * inv;
  const float3 eye = u.eye.xyz, r = u.d0.xyz + u.dx.xyz * ndc.x + u.dy.xyz * ndc.y;
  const float e = along(eye, d);
  const float high = planeOf(d, c0 + step * float2(near & 1, near >> 1), u.eye.w * depth.Load(int3(nearAt, 0)) + u.d0.w) - e;
  const float t = high / along(r, d);
  s.t = t;
  s.from = eye + r * t;
  if (centred && !kTemporal && u.look.x <= 0.0) return s;
  const float2 q0 = across(eye, d) / kTexelMetres + 0.5 * kTexels, g0 = across(u.d0.xyz, d) / kTexelMetres;
  const float2 ga = across(u.dx.xyz, d) / kTexelMetres, gb = across(u.dy.xyz, d) / kTexelMetres;
  const float2 here = q0 + (g0 + ga * ndc.x + gb * ndc.y) * t;
  float2 gx, gy;
  texelSteps(w, s.from, s.from, r, t, gx, gy);
  if (kTemporal) s.id = texelId(w, s.from, here);
  if (!centred) {
    const float4 nx = c0.x + float4(0.0, step.x, 0.0, step.x), ny = c0.y + float4(0.0, 0.0, step.y, step.y);
    const float4 t4 = high / (along(u.d0.xyz, d) + along(u.dx.xyz, d) * nx + along(u.dy.xyz, d) * ny);
    const float4 pa = q0.x + (g0.x + ga.x * nx + gb.x * ny) * t4, pb = q0.y + (g0.y + ga.y * nx + gb.y * ny) * t4;
    const float4 off = abs(floor(pa) - floor(here.x)) + abs(floor(pb) - floor(here.y));
    int best = near;
    [unroll] for (int i = 0; i < 4; ++i) {
      if (off[i] < off[best]) best = i;
    }
    if (best != near) s.colour = scene.Load(int3(base + int2(best & 1, best >> 1), 0)).rgb;
    const float2 sx = gx * more.x, sy = gy * more.y;
    const bool own = off[best] == 0.0;
    if (!own || max(dot(sx, sx), dot(sy, sy)) > 0.5625) {
      const float3 rest = float3(0.0, 0.0, 0.0);
      const float3 mineArt = artSeen(w, here, rest, gx, gy) + kArtEps;
      const float3 light = s.colour / (artSeen(w, float2(pa[best], pb[best]), rest, sx, sy) + kArtEps);
      s.colour = light * mineArt;
      if (!own) {
        s.how = kBorrowed;
        s.age = 255u;
        if (kTemporal && u.eyeWas.w > 0.5) {
          const float2 uvWas = wasAt(s.from);
          float3 c = float3(0.0, 0.0, 0.0);
          uint age = 255u;
          if (uvWas.x >= 0.0) age = keptTexel(uvWas, s.id, c);
          if (age < uint(u.look.w)) {  // as sampleAt's
            float3 lo = light, hi = light;
            [loop] for (int i = 0; i < 4; ++i) {
              if (i == best) continue;
              const float3 l = scene.Load(int3(base + int2(i & 1, i >> 1), 0)).rgb / (artSeen(w, float2(pa[i], pb[i]), rest, sx, sy) + kArtEps);
              lo = min(lo, l);
              hi = max(hi, l);
            }
            s.how = kKept;
            s.colour = clamp(c / mineArt, lo * 0.8, hi * 1.25) * mineArt;
            s.age = age + 1u;
          }
        }
      }
    }
  }
  if (u.look.x > 0.0) {
    bool x;
    const float3 rest = float3(0.0, 0.0, 0.0);
    const float2 a = toSide(here, gx, gy, x), b = otherSide(here, x);
    const float at1 = length(moveFor(a, gx, gy)), at2 = length(moveFor(b, gx, gy)), half = 0.5 * u.look.x;
    if (at1 < half || at2 < half) {
      const float3 light = s.colour / (artSeen(w, here, rest, gx, gy) + kArtEps);
      if (at1 < half) {
        s.next = light * (artSeen(w, floor(here) + 0.5 + sign(a), rest, gx, gy) + kArtEps);
        s.nextW = 0.5 - at1 / u.look.x;
      }
      if (at2 < half) {
        s.next2 = light * (artSeen(w, floor(here) + 0.5 + sign(b), rest, gx, gy) + kArtEps);
        s.next2W = 0.5 - at2 / u.look.x;
      }
    }
  }
  return s;
}

float3 shown(float3 c) { return turn.mode == 1 ? agx(c, turn.exposure, turn.power, turn.saturation) : c; }

// --- The overlays (marker.slang's, path.slang's, outline.slang's look) at the picture's size ---
//
// The tile borders and the path lie on the ground a little lifted, pulled 10 cm toward the camera: each is met as a
// level plane at its height there, shown where that's no farther than what the pixel shows (its rebuilt distance)
// and 10 cm; their coverage of the pixel from the distance to their sides in pixels, the plane's footprint worked
// out (not derivatives: those jump where what's shown does). The outline's rim, as outline.slang has it.

static const float kOverLift = 0.02, kOverPull = 0.1, kBorderWidth = 0.05;

// Over a level plane met at t along r: how far a step of a pixel across the picture moves the point, in x and z.
void planeSteps(float3 r, float t, out float2 sx, out float2 sy) {
  const float3 px = u.dx.xyz * (2.0 / u.size.x), py = u.dy.xyz * (2.0 / u.size.y);
  sx = (px.xz - r.xz * (px.y / r.y)) * t;
  sy = (py.xz - r.xz * (py.y / r.y)) * t;
}
float coverAt(float d, float2 g, float2 sx, float2 sy) {  // d metres inside, g its way in xz
  return saturate(0.5 + d / max(length(float2(dot(g, sx), dot(g, sy))), 1e-6));
}
// A border's height at xz: along its nearest side, between that side's corners and middle.
float borderHeight(int i, float2 xz) {
  const float4 c = u.borders[4 * i + 1], h0 = u.borders[4 * i + 2], h1 = u.borders[4 * i + 3];
  const float2 q = clamp((xz - c.xz) / max(c.w, 1e-3), -1.0, 1.0);
  float a, m, b, s;  // the side's corners and middle, and where along it (-1..1)
  if (abs(q.x) > abs(q.y)) {
    s = q.y;
    if (q.x > 0.0) { a = h0.z; m = h0.w; b = h1.x; } else { a = h0.x; m = h1.w; b = h1.z; }
  } else {
    s = q.x;
    if (q.y < 0.0) { a = h0.x; m = h0.y; b = h0.z; } else { a = h1.z; m = h1.y; b = h1.x; }
  }
  return s < 0.0 ? lerp(m, a, -s) : lerp(m, b, s);
}
// A level plane at height h met by the ray: its t, or -1.
float levelAt(float3 eye, float3 r, float h) {
  const float t = abs(r.y) > 1e-6 ? (h - eye.y) / r.y : -1.0;
  return t > 0.0 ? t : -1.0;
}
// The path's nearest piece to xz: the distance in from its side (metres), the way that grows it, and its height there.
float pathIn(float2 xz, out float2 way, out float height) {
  const int n = int(u.overlays.y);
  const float half = 0.5 * u.pathWidth.x;
  float best = -1e9;
  way = float2(1.0, 0.0);
  height = u.path[0].y;
  for (int i = 0; i + 1 < n; ++i) {
    const float3 a = u.path[i].xyz, b = u.path[i + 1].xyz;
    const float2 ab = b.xz - a.xz;
    const float len = length(ab);
    const float2 dir = len > 1e-5 ? ab / len : float2(1.0, 0.0), side = float2(-dir.y, dir.x);
    const float s = dot(xz - a.xz, dir), across = dot(xz - a.xz, side);
    // Its own ends flat where the path ends, else round (the pieces meet without a gap or an overlap).
    const bool first = i == 0, last = i + 2 >= n;
    float d;
    float2 g;
    if ((s < 0.0 && first) || (s > len && last)) {
      const float past = s < 0.0 ? -s : s - len;
      d = min(half - abs(across), -past);
      g = half - abs(across) < -past ? -side * sign(across) : (s < 0.0 ? dir : -dir);
    } else {
      const float2 near = a.xz + dir * clamp(s, 0.0, len);
      const float2 off = xz - near;
      const float l = length(off);
      d = half - l;
      g = l > 1e-6 ? -off / l : side;
    }
    if (d > best) {
      best = d;
      way = g;
      height = lerp(a.y, b.y, len > 1e-5 ? saturate(s / len) : 0.0);
    }
  }
  return best;
}
// How long the ray is in the box (as outline.slang's chord), less than 0 when it misses; and where it goes in.
float chordOf(float3 eye, float3 inv, float3 lo, float3 hi, out float tIn) {
  const float3 t0 = (lo - eye) * inv, t1 = (hi - eye) * inv;
  const float3 n3 = min(t0, t1), f3 = max(t0, t1);
  tIn = max(max(n3.x, n3.y), n3.z);
  return min(min(f3.x, f3.y), f3.z) - tIn;
}

// What the overlays put over the pixel whose ray is r and shows something at t: rgb, a the share. In uniform control
// flow (the outline's coverage takes derivatives).
float4 overlayAt(float2 uv, float t) {
  const float2 ndc = uv * 2.0 - 1.0;
  const float3 eye = u.eye.xyz, r = u.d0.xyz + u.dx.xyz * ndc.x + u.dy.xyz * ndc.y;
  float3 c = float3(0.0, 0.0, 0.0);
  float a = 0.0;
  const float3 p = eye + r * t;
  for (int i = 0; i < int(u.overlays.x); ++i) {
    const float4 mid = u.borders[4 * i + 1];
    const float half = mid.w;
    if (any(abs(p.xz - mid.xz) > half + 1.0)) continue;
    // Its plane where the shown point is, then where the ray meets it.
    float h = borderHeight(i, p.xz) + kOverLift;
    float ts = levelAt(eye, r, h);
    if (ts < 0.0) continue;
    h = borderHeight(i, (eye + r * ts).xz) + kOverLift;
    ts = levelAt(eye, r, h);
    if (ts < 0.0 || ts - kOverPull > t) continue;
    const float2 q = (eye + r * ts).xz - mid.xz;
    float2 sx, sy;
    planeSteps(r, ts, sx, sy);
    const bool alongX = abs(q.x) > abs(q.y);
    const float2 g = alongX ? float2(sign(q.x), 0.0) : float2(0.0, sign(q.y));  // the way out
    const float d = max(abs(q.x), abs(q.y));
    const float k = coverAt(half - d, g, sx, sy) * coverAt(d - (half - kBorderWidth), g, sx, sy) * u.borders[4 * i].a;
    c = lerp(c, u.borders[4 * i].rgb, k);
    a = a + k * (1.0 - a);
  }
  if (u.overlays.y > 1.5 && all(p.xz > u.pathBox.xy - 1.0) && all(p.xz < u.pathBox.zw + 1.0)) {
    float2 way;
    float h;
    pathIn(p.xz, way, h);
    float ts = levelAt(eye, r, h + kOverLift);
    if (ts > 0.0) {
      pathIn((eye + r * ts).xz, way, h);
      ts = levelAt(eye, r, h + kOverLift);
    }
    if (ts > 0.0 && ts - kOverPull <= t) {
      const float d = pathIn((eye + r * ts).xz, way, h);
      float2 sx, sy;
      planeSteps(r, ts, sx, sy);
      const float k = coverAt(d, way, sx, sy) * u.pathColour.a;
      c = lerp(c, u.pathColour.rgb, k);
      a = a + k * (1.0 - a);
    }
  }
  if (u.overlays.z > 0.5) {
    const float3 inv = 1.0 / (abs(r) < 1e-6 ? sign(r + 1e-12) * 1e-6 : r);
    const float grow = u.outlineGrow.x;
    for (int i = 0; i < int(u.overlays.z); ++i) {
      const float3 lo = u.outline[2 * i].xyz, hi = u.outline[2 * i + 1].xyz;
      float tIn, tIgnore;
      // (Held near the edge: a ray along a slab misses by an endless length, and a neighbour's that doesn't would make
      // the step a pixel endless and the cover half.)
      const float outer = clamp(chordOf(eye, inv, lo - grow, hi + grow, tIn), -0.5, 0.5), inner = clamp(chordOf(eye, inv, lo, hi, tIgnore), -0.5, 0.5);
      const float ko = saturate(0.5 + outer / max(length(float2(ddx(outer), ddy(outer))), 1e-9));
      const float ki = saturate(0.5 + inner / max(length(float2(ddx(inner), ddy(inner))), 1e-9));
      // Hidden where what's shown is nearer than where the ray goes in (its own front face hides nothing: the rim's
      // ray goes past the box).
      const float k = tIn > t * 1.001 ? 0.0 : ko * (1.0 - ki) * u.outlineColour.a;
      c = lerp(c, u.outlineColour.rgb, k);
      a = a + k * (1.0 - a);
    }
  }
  return float4(a > 0.0 ? c : float3(0.0, 0.0, 0.0), a);
}

// --- BXAA-T: BXAA over the frames (kTemporal at the full size) ---
//
// The draw is moved a different part of a pixel each frame (the Halton sequence), so each pixel's own small pixel is
// an exact sample of a different place in it, its texel's colour as it is. Kept over the frames, those add up to the
// share of the pixel each face covers: DLAA's way, with nothing borrowed or filtered. Last frame's is found where the
// world point the pixel shows was then (a rig's face, a leaf's sway, where they were), read between its four pixels,
// and held within what this frame's 3 x 3 pixels round it saw, so nothing that's gone lingers. The texels' own edges
// keep the bxss_edges rule: the texel a sample shows is chosen as if the draw had moved only that share of the way,
// the next texel's art in this one's light (off: the texel at the pixel's middle; one: all the way, a supersampled
// picture's). The kept word (keepWord): x red and green, y blue (half floats) and the frames kept (bits 16-23), z the
// face's word (the tiles' flat test reads it; keepFace). Its distance (w) isn't kept: only BXSS-T reads one.

static const float kBxaaMost = 12.0;  // frames kept at most: a frame's share never under 1 / 13

// Half floats by hand (f32tof16 asks for the Float16 and Int16 capabilities, which the phones may lack): not below 0,
// the smallest flushed to 0.
uint toHalf(float f) {
  const uint x = asuint(max(f, 0.0));
  const int e = int((x >> 23) & 0xFFu) - 112;
  if (e <= 0) return 0u;
  if (e >= 31) return 0x7BFFu;
  return min((uint(e) << 10) + (((x & 0x7FFFFFu) + 0x1000u) >> 13), 0x7BFFu);
}
float fromHalf(uint h) { return (h & 0x7C00u) == 0u ? 0.0 : asfloat((((h >> 10) & 31u) + 112u) << 23 | (h & 0x3FFu) << 13); }
uint4 keepWord(float3 c, uint frames, uint code, float t) {
  return uint4(toHalf(c.r) | (toHalf(c.g) << 16), toHalf(c.b) | (min(frames, 255u) << 16), code, asuint(t));
}
float3 keptColour(uint2 h) { return float3(fromHalf(h.x & 0xFFFFu), fromHalf(h.x >> 16), fromHalf(h.y & 0xFFFFu)); }

Sample bxaaT(float2 uv) {
  Sample s;
  s.how = kExact;
  s.next = s.next2 = float3(0.0, 0.0, 0.0);
  s.nextW = s.next2W = 0.0;
  s.id = 0u;
  s.age = 0u;
  const int2 last = int2(u.size.zw) - 1;
  const int2 px = clamp(int2(uv * u.size.xy), int2(0, 0), last);
  const float2 shift = float2(u.dx.w, u.dy.w);
  const float4 seen = scene.Load(int3(px, 0));
  const uint code = seen.a < kFace ? 0u : codes.Load(int3(px, 0));
  const float view = u.eye.w * depth.Load(int3(px, 0)) + u.d0.w;
  const float t = min(1.0 / max(view, 1e-6), 1e5);
  const float2 ndc = uv * 2.0 - 1.0, nj = (float2(px) + 0.5 + shift) / u.size.zw * 2.0 - 1.0;
  const float3 eye = u.eye.xyz, r0 = u.d0.xyz + u.dx.xyz * ndc.x + u.dy.xyz * ndc.y, rj = u.d0.xyz + u.dx.xyz * nj.x + u.dy.xyz * nj.y;
  const float3 from = eye + rj * t;
  float3 c = seen.rgb;
  s.code = code;
  s.t = t;
  s.from = from;
  if (code == 0u) s.how = kOther;

  // The texels' edges by the rule: the texel at the pixel's middle moved that share of the way to this sample's.
  if (code != 0u && u.look.x < 0.999) {
    const Meet m0 = meet(code, from, eye, r0);
    if (m0.hit) {
      const float2 at = texelsAt(code, from), pick = m0.at + (at - m0.at) * saturate(u.look.x);
      if (any(floor(pick) != floor(at))) {
        float2 gx, gy;
        texelSteps(code, from, from, rj, t, gx, gy);
        const float3 rest = kindOf(code) == 6u ? from - leafSway(from, u.dxWas.w) : m0.rest;
        if (!holed(code) || artAt(code, pick, rest).a >= 0.5) {
          c = c / (artSeen(code, at, rest, gx, gy) + kArtEps) * (artSeen(code, pick, rest, gx, gy) + kArtEps);
          s.how = kBorrowed;
        }
      }
    }
  }

  // This frame's 3 x 3 round it: what the kept colour may be.
  float3 lo = c, hi = c;
  [unroll] for (int k = 0; k < 9; ++k) {
    if (k == 4) continue;
    const float3 n = scene.Load(int3(clamp(px + int2(k % 3 - 1, k / 3 - 1), int2(0, 0), last), 0)).rgb;
    lo = min(lo, n);
    hi = max(hi, n);
  }
  // Last frame's, where the point at the pixel's middle was.
  uint frames = 0u;
  float3 kept = c;
  float moved = 0.0;  // pixels since last frame
  if (u.eyeWas.w > 0.5) {
    const float3 p = eye + r0 * t;
    const float2 uvWas = code != 0u && hasWas(code) ? wasAt(placeWas(code, p, texelsAt(code, p))) : code != 0u && !hasWas(code) ? float2(-1.0, -1.0) : wasAt(p);
    moved = uvWas.x >= 0.0 ? length((uvWas - uv) * u.size.xy) : 0.0;
    if (uvWas.x >= 0.0) {
      // Between its 4 x 4 pixels, Catmull-Rom's way (between 2 x 2 it's blurred a little more each frame it moves);
      // standing still, the one it was.
      const float2 at = uvWas * u.size.xy - 0.5;
      const int2 b = int2(floor(at));
      const float2 f = at - float2(b);
      float3 sum = float3(0.0, 0.0, 0.0);
      float total = 0.0;
      uint least = 255u;
      if (all(abs(f) < 1e-3) || all(abs(f - 1.0) < 1e-3)) {
        const uint2 h = was.Load(int3(clamp(int2(round(at)), int2(0, 0), last), 0));
        sum = keptColour(h);
        total = 1.0;
        least = h.y >> 16;
      } else {
        const float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f), w2 = f * (0.5 + f * (2.0 - 1.5 * f)),
                     w3 = f * f * (-0.5 + 0.5 * f);
        [unroll] for (int y = 0; y < 4; ++y) {
          [unroll] for (int x = 0; x < 4; ++x) {
            const int2 q = clamp(b + int2(x - 1, y - 1), int2(0, 0), last);
            const float w = (x == 0 ? w0.x : x == 1 ? w1.x : x == 2 ? w2.x : w3.x) * (y == 0 ? w0.y : y == 1 ? w1.y : y == 2 ? w2.y : w3.y);
            const uint2 h = was.Load(int3(q, 0));
            sum += keptColour(h) * w;
            total += w;
            if ((x == 1 || x == 2) && (y == 1 || y == 2)) least = min(least, h.y >> 16);
          }
        }
      }
      if (total > 0.5 && least > 0u) {
        kept = clamp(sum / total, lo, hi);
        frames = min(least, uint(kBxaaMost));
      }
    }
  }
  // Moving, what's kept is read between pixels and lags a little each frame: there this frame's BXAA counts for more,
  // as it has the pixel (its edges smoothed by their distance), and a frame's own sample for less.
  float share = 1.0 / (float(frames) + 1.0);
  if (moved > 0.05) {
    const Sample now = sampleAt(uv);
    float3 smooth = now.colour;
    if (now.nextW > 0.0) smooth += (now.next - now.colour) * now.nextW;
    if (now.next2W > 0.0) smooth += (now.next2 - now.colour) * now.next2W;
    c = lerp(c, smooth, saturate(moved * 2.0));
    share = max(share, saturate(moved * 0.25));
  }
  s.colour = lerp(kept, c, share);
  if (frames > 0u) s.how = kKept;
  const uint4 k = keepWord(s.colour, frames + 1u, code, t);
  keep[px] = k.xy;
  keepFace[px] = k.z;  // (the tiles' flat test reads it; the distance isn't kept)
  return s;
}

// Each tile by what the small pixels it may read saw: a group a tile, its reads shared out among its threads (one
// thread a tile, BXSS-T's look at last frame's picture over the tile, up to a thousand reads in a row, was 0.23 ms at
// 1440p). Every test is an and or an or over the reads, so the order they're taken in changes nothing.
groupshared uint gTileRest, gTileMore, gTileFlat;
[shader("compute")]
[numthreads(64, 1, 1)]
void tilesMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
  const int2 count = tileCount(), tile = int2(group.xy);
  if (any(tile >= count)) return;
  const float2 scale = u.size.zw / u.size.xy;
  const int2 last = int2(u.size.zw) - 1;
  const int2 lo = max(int2(floor(float2(tile * kTile) * scale)) - 2, int2(0, 0)),
             hi = min(int2(ceil(float2((tile + 1) * kTile) * scale)) + 2, last);
  const float2 shift = float2(u.dx.w, u.dy.w);
  const uint w = codes.Load(int3(lo, 0)), d = (w >> 12) & 7u;
  const float3 eye = u.eye.xyz;
  float2 n = (float2(lo) + 0.5 + shift) / u.size.zw * 2.0 - 1.0;
  const float high = planeOf(d, n, u.eye.w * depth.Load(int3(lo, 0)) + u.d0.w) - along(eye, d);
  if (lane == 0u) {
    gTileRest = 0u;
    gTileMore = 0u;
    gTileFlat = whole(w) ? 1u : 0u;
  }
  GroupMemoryBarrierWithGroupSync();
  bool rest = false, more = false, flat = true;  // more: not plain
  // Four small pixels a read: those at (0,0) (1,0) (0,1) (1,1) from each, past the last one it again.
  const float2 inv = 1.0 / u.size.zw;
  const float3 rx = u.dx.xyz, ry = u.dy.xyz;
  const int across = (hi.x - lo.x) / 2 + 1, reads = across * ((hi.y - lo.y) / 2 + 1);
  for (int i = int(lane); i < reads && !rest; i += 64) {
    const int x = lo.x + 2 * (i % across), y = lo.y + 2 * (i / across);
    const float2 mid = (float2(x, y) + 1.0) * inv;
    const uint4 v = codes.Gather(near4, mid).wzxy;
    [unroll] for (int k = 0; k < 4; ++k) {
      more = more || !plain(v[k]);
      rest = rest || !solid(v[k]);
    }
    flat = flat && all(v == w);
    if (!flat) continue;
    const int2 a = min(int2(x, y), last), b = min(a + 1, last);
    const float4 nx = (float4(a.x, b.x, a.x, b.x) + 0.5 + shift.x) * inv.x * 2.0 - 1.0, ny = (float4(a.y, a.y, b.y, b.y) + 0.5 + shift.y) * inv.y * 2.0 - 1.0;
    const float4 t = high / (along(u.d0.xyz, d) + along(rx, d) * nx + along(ry, d) * ny);
    flat = all(abs(t * (u.eye.w * depth.Gather(near4, mid).wzxy + u.d0.w) - 1.0) < 2e-4) && all(scene.GatherAlpha(mid) >= kFace);
  }
  if (rest) InterlockedOr(gTileRest, 1u);
  if (more) InterlockedOr(gTileMore, 1u);
  if (!flat) InterlockedAnd(gTileFlat, 0u);
  GroupMemoryBarrierWithGroupSync();
  rest = gTileRest != 0u;
  more = gTileMore != 0u;
  flat = gTileFlat != 0u;
  if (flat && !rest && kTemporal && u.eyeWas.w > 0.5) {
    // BXSS-T: a face last frame's picture showed there may still be here, too thin for this frame's.
    float2 a = float2(1.0, 1.0), b = float2(0.0, 0.0);
    for (int k = 0; k < 4; ++k) {
      n = clamp(float2((tile + int2(k & 1, k >> 1)) * kTile) / u.size.xy, 0.0, 1.0) * 2.0 - 1.0;
      const float3 r = u.d0.xyz + u.dx.xyz * n.x + u.dy.xyz * n.y;
      const float2 v = wasAt(eye + r * (high / along(r, d)));
      flat = flat && v.x >= 0.0;
      a = min(a, v);
      b = max(b, v);
    }
    const int2 from = int2(floor(a * u.size.xy)) - 1, to = int2(ceil(b * u.size.xy)) + 1, end = int2(u.size.xy) - 1;
    flat = flat && all(to - from < 2 * kTile);
    if (flat) {  // the same in every thread of the group: the barriers below are met by all or none
      const int wide = to.x - from.x + 1, box = wide * (to.y - from.y + 1);
      for (int i = int(lane); i < box && flat; i += 64)
        flat = wasFace.Load(int3(clamp(from + int2(i % wide, i / wide), int2(0, 0), end), 0)) == w;
      GroupMemoryBarrierWithGroupSync();  // every thread has read gTileFlat above
      if (!flat) InterlockedAnd(gTileFlat, 0u);
      GroupMemoryBarrierWithGroupSync();
      flat = gTileFlat != 0u;
    }
  }
  if (lane != 0u) return;
  const uint kind = rest ? 1u : flat ? 2u : more ? 3u : 0u;
  uint at;
  InterlockedAdd(tilesOut[4u * kind], 6u, at);
  tilesOut[kTileList + kind * uint(count.x * count.y) + at / 6u] = uint(tile.x) | (uint(tile.y) << 16);
}

struct VertexOut {
  float4 position : SV_Position;
  float2 uv : TEXCOORD0;
};
// A tile's two triangles, turned as output.slang's picture is.
[shader("vertex")]
VertexOut vsTile(uint vertex : SV_VulkanVertexID) {
  static const int2 kCorners[6] = {int2(0, 0), int2(1, 0), int2(1, 1), int2(0, 0), int2(1, 1), int2(0, 1)};
  const int2 count = tileCount();
  const uint t = tiles[kTileList + (kFlat ? 2u : kPlain ? 0u : kSolid ? 3u : 1u) * uint(count.x * count.y) + vertex / 6u];
  const float2 uv = min(float2((int2(int(t & 0xFFFFu), int(t >> 16)) + kCorners[vertex % 6u]) * kTile), u.size.xy) / u.size.xy;
  VertexOut o;
  o.uv = uv;
  const float2 p = turn.quarters == 1 ? float2(1.0 - uv.y, uv.x) : (turn.quarters == 3 ? float2(uv.y, 1.0 - uv.x) : uv);
  o.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
  return o;
}

// In output.slang fsMain's place.
[shader("fragment")]
float4 fsMain(float4 position : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
  Sample first;
  const bool fullT = kTemporal && u.size.x == u.size.z && u.size.y == u.size.w;
  if (fullT) first = bxaaT(uv);
  else if (kFlat) first = flatAt(uv);
  else first = sampleAt(uv);
  // (Over the 2 x 2 pixels a derivative is taken over, so they all take it: overlayAt's outline needs them.)
  const float2 quad = floor((uv * u.size.xy - 0.5) * 0.5) * 2.0;
  if (u.overlays.x + u.overlays.y + u.overlays.z > 0.5 && all(quad + 2.0 >= u.overlayRect.xy * u.size.xy) &&
      all(quad <= u.overlayRect.zw * u.size.xy)) {
    // Over what the pixel shows, and what it's smoothed with (near enough: the overlay's own edge is smoothed here).
    const float4 o = overlayAt(uv, first.t > 0.0 ? first.t : 1.0 / max(u.eye.w * depth.SampleLevel(near4, uv, 0.0) + u.d0.w, 1e-6));
    if (o.a > 0.0) {
      const float3 oc = o.rgb / o.a;  // (c was blended in over black)
      first.colour = lerp(first.colour, oc, o.a);
      first.next = lerp(first.next, oc, o.a);
      first.next2 = lerp(first.next2, oc, o.a);
    }
  }
  const float3 own = shown(first.colour);
  float3 colour = own;
  if (first.nextW > 0.0) colour += (shown(first.next) - own) * first.nextW;
  if (first.next2W > 0.0) colour += (shown(first.next2) - own) * first.next2W;
  if (kTemporal && !fullT) {
    // y: the identity; for what has none, a 255 that says the pixel is there.
    const int2 px = int2(uv * u.size.xy);
    keep[px] = uint2(packE5(first.colour), first.code != 0u ? (first.id << 8) | min(first.age, 255u) : 255u);
    keepFace[px] = first.code;
    keepFar[px] = asuint(first.t);
  }
  if (u.look.z > 0.5) {
    static const float3 kHow[5] = {float3(0.1, 0.8, 0.2), float3(1.0, 0.8, 0.1), float3(1.0, 0.1, 0.1), float3(0.2, 0.4, 1.0),
                                   float3(0.9, 0.2, 0.9)};
    colour = kHow[first.how] * (0.15 + 0.85 * saturate(sqrt(dot(shown(first.colour), float3(0.2126, 0.7152, 0.0722)))));
  }
  return float4(colour, 1.0);
}
