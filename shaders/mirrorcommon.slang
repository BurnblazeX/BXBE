#pragma once
// --- Mirror light: the frame's mirror rectangles and their texels' cache (render/mirrors.h) ---
//
// The list (binding 37): [0] (rectangles, mirror texels, the sun terms' slices: 1 all this frame, glass_glare back:
// 1 the back faces' glare, mirrorBackGlare), [1], [2]
// each lane's light's row in Tier B's light list (fieldlamp.slang), -1 none; [3], [4] each lane's weight (fading
// in or out: render/mirrors.h easeMirrorLanes);
// then four float4 a rectangle: (axis, sign, plane, mask: bit j mirrored
// light j reaches it, kMirrorSunBit the sun does), (u, v min, u, v max:
// metres along its plane's axes), (its reflected sun's box min xyz, its first
// mirror texel), (the box's max xyz, its texels along u).
//
// The cache (binding 38): kMirrorWords a mirror texel (kTexelMetres each, row
// by row from its rectangle's first), written each frame by texelgi.slang
// mirrorCacheMain and read by mirrorLightAt (below): the sun's and
// each mirrored light's pair, (what the texel sends that way: its Fresnel at
// the light's angle times its smoothness times the shadow on its way to the
// light, rgbBits; where it sends it and how wide: mirrorLobeBits).
[[vk::binding(37, 0)]] StructuredBuffer<float4> mirrors;
[[vk::binding(38, 0)]] RWStructuredBuffer<uint> mirrorCache;

static const uint kMirrorLights = 6;  // lanes
static const uint kMirrorWords = 2u * (1u + kMirrorLights);
static const uint kMirrorHeader = 5;
// Lane j's light's row in the light list (-1 none) and its weight.
int mirrorLightRow(uint j) { return int(mirrors[1u + j / 4u][j % 4u]); }
float mirrorLightWeight(uint j) { return mirrors[3u + j / 4u][j % 4u]; }
static const uint kMirrorSunBit = 1u << kMirrorLights;
static const float kMirrorReach = 24.0;
static const uint kMirrorViewFlag = 256u;  // texelparams.slang flags: pbr_view mirror
// A texel throws mirror light past this smoothness (its _s red), all of its Fresnel from the next (render/mirrors.h).
static const float kMirrorSmoothStart = 128.0 / 255.0;
static const float kMirrorSmoothFull = 192.0 / 255.0;
float mirrorShare(float rough) { return saturate((1.0 - rough - kMirrorSmoothStart) / (kMirrorSmoothFull - kMirrorSmoothStart)); }

struct MirrorRect {
  uint axis, ua, va;
  float3 n;
  float plane;
  uint mask;
  float4 uv;  // min u, v; max u, v
  float3 lo, hi;
  uint base, nu;
};

MirrorRect mirrorRect(uint r) {
  const uint at = kMirrorHeader + 4u * r;
  const float4 a = mirrors[at], b = mirrors[at + 1u], c = mirrors[at + 2u], d = mirrors[at + 3u];
  MirrorRect m;
  m.axis = uint(a.x);
  m.ua = m.axis == 0u ? 1u : 0u;
  m.va = m.axis == 2u ? 1u : 2u;
  m.n = float3(0.0, 0.0, 0.0);
  m.n[m.axis] = a.y;
  m.plane = a.z;
  m.mask = uint(a.w);
  m.uv = b;
  m.lo = c.xyz;
  m.hi = d.xyz;
  m.base = uint(c.w);
  m.nu = uint(d.w);
  return m;
}

// Where a ray from p along d crosses m's plane inside it, past a texel: t (metres).
bool mirrorCross(MirrorRect m, float3 p, float3 d, out float t) {
  t = 0.0;
  const float da = d[m.axis];
  if (abs(da) < 1e-5) return false;
  t = (m.plane - p[m.axis]) / da;
  const float3 h = p + d * t;
  return t > kTexelMetres && h[m.ua] >= m.uv.x && h[m.ua] <= m.uv.z && h[m.va] >= m.uv.y && h[m.va] <= m.uv.w;
}

// The mirror texel of m at h (on its plane).
uint mirrorTexelAt(MirrorRect m, float3 h) {
  const uint nv = uint(round((m.uv.w - m.uv.y) / kTexelMetres));
  const uint iu = uint(clamp(int(floor((h[m.ua] - m.uv.x) / kTexelMetres)), 0, int(m.nu) - 1));
  const uint iv = uint(clamp(int(floor((h[m.va] - m.uv.y) / kTexelMetres)), 0, int(nv) - 1));
  return m.base + iv * m.nu + iu;
}

// What m sends along -D from round h (on its plane): its texels' cache words at word (0 the sun, 2 + 2j light
// j's) times their lobes toward -D, over the patch the light's disc covers there (foot metres across: the
// sun's or the flame's width seen from the receiver, at the mirror), so a receiver takes the mean of what
// the texels there send, as the light's disc does: one texel each drew the mirror's bumps and art as grain
// (WebBXB's single read), and at least a texel across, so up close it's still not each texel's own.
// Off the rectangle, nothing.
static const uint kMirrorTaps = 12u;
float3 mirrorSent(MirrorRect m, float3 h, float3 D, float foot, uint word) {
  float3 sum = float3(0.0, 0.0, 0.0);
  foot = max(foot, kTexelMetres);
  for (uint i = 0u; i < kMirrorTaps; ++i) {
    const float rho = sqrt((float(i) + 0.5) / float(kMirrorTaps)) * foot;
    const float phi = float(i) * 2.39996323;
    float3 p = h;
    p[m.ua] += rho * cos(phi);
    p[m.va] += rho * sin(phi);
    if (p[m.ua] < m.uv.x || p[m.ua] > m.uv.z || p[m.va] < m.uv.y || p[m.va] > m.uv.w) continue;
    const uint at = mirrorTexelAt(m, p) * kMirrorWords + word;
    sum += rgbValue(mirrorCache[at]) * mirrorLobe(mirrorCache[at + 1u], -D);
  }
  return sum / float(kMirrorTaps);
}

// Where a texel sends a light (reflect(-l, its bumped normal)) and the lobe's width (alpha, at least the light's size).
uint mirrorLobeBits(float3 r, float width) {
  const int3 q = int3(round(clamp(r, -1.0, 1.0) * 127.0));
  return uint(q.x & 255) | (uint(q.y & 255) << 8) | (uint(q.z & 255) << 16) | (uint(round(saturate(width) * 255.0)) << 24);
}
// Where it sends it, and how wide (mirrorLobeBits back).
float3 mirrorLobeWay(uint bits) {
  return normalize(float3(float(int(bits << 24) >> 24), float(int(bits << 16) >> 24), float(int(bits << 8) >> 24)) + 1e-6);
}
float mirrorLobeWidth(uint bits) { return max(float(bits >> 24) / 255.0, 1.0 / 255.0); }
// How much of it goes toward back (WebBXB's: exp((r . back - 1) / width^2), 1 dead on).
float mirrorLobe(uint bits, float3 back) {
  const float3 r = normalize(float3(float(int(bits << 24) >> 24), float(int(bits << 16) >> 24), float(int(bits << 8) >> 24)) + 1e-6);
  const float w = max(float(bits >> 24) / 255.0, 1.0 / 255.0);
  return exp((dot(r, back) - 1.0) / (w * w));
}

// Glass's second reflection (glass_glare back; WebBXB's glassBackGlare): the
// receiver's ray along D meets m at H1, a glass face; the light came out
// there having gone in (1 - F), across the slab (its glass cells behind H1, to
// air: against something it's no mirror), off its back face and back
// across: the same lobe and way as the front's (w, its weight), times the
// slab's way in and out and its tint over twice the slab, where it went in
// (H3, displaced by the refraction) is still on m. 0 with it off or no glass.
float3 mirrorBackGlare(MirrorRect m, float3 H1, float3 D, float3 w) {
  if (mirrors[0].w < 0.5) return float3(0.0, 0.0, 0.0);
  const float voxel = asfloat(fieldTiles[3]);
  const int3 v = int3(floor(fieldLocal(H1 - m.n * (0.5 * voxel))));
  uint word;
  if (!fieldGlassyAt(v, word)) return float3(0.0, 0.0, 0.0);
  const int gs = kFieldVoxels / kGridCells;
  const int3 step = -int3(m.n) * gs;
  int3 at = v;
  uint other;
  int cells = 0;
  while (cells < 32 && fieldGlassyAt(at, other)) at += step, ++cells;
  if (fieldDistance(at, fieldTileCount()) <= 0.0) return float3(0.0, 0.0, 0.0);  // its back against something
  const float thick = float(cells) * kTexelMetres * kTexels / float(kGridCells);
  const float3 t1 = refract(D, m.n, 1.0 / 1.5);  // glass's ior (F0 0.04)
  if (dot(t1, t1) < 1e-6) return float3(0.0, 0.0, 0.0);
  const float s = thick / max(abs(dot(t1, m.n)), 1e-3);
  const float3 H3 = H1 + t1 * s + reflect(t1, m.n) * s;
  if (H3[m.ua] < m.uv.x || H3[m.ua] > m.uv.z || H3[m.va] < m.uv.y || H3[m.va] > m.uv.w) return float3(0.0, 0.0, 0.0);
  bool solid;
  const float4 pane = fieldPaneEntered(word, v, fieldLocal(H1), t1, 0.0, int(m.axis), solid);
  if (solid) return float3(0.0, 0.0, 0.0);
  return w * pane.w * exp(pane.xyz * (2.0 * s / (kTexelMetres * kTexels)));
}

// --- Mirror light (render/mirrors.h): the sun and the mirrored lights off the mirrors ---
//
// From the texel centred c (face n, bumped nS), the sun is seen in a mirror
// along D = reflect(L, N), a light at its image (its place flipped across the
// mirror's plane): where that ray crosses a mirror rectangle, the mirror
// texel there sends what its cache words say (texelgi.slang mirrorCacheMain:
// its Fresnel, smoothness and the shadow on its way to the light) times its
// lobe toward the texel (its bumps send the light elsewhere: a rivet's
// patch goes dark). The texel marches its own leg to the mirror (the field's
// cone, as wide as the sun's or the flame's over the whole path, stopped two
// voxels short of the mirror's face) and the cards on it. A light falls off
// over the whole path (to its image). Lit as a light: the lamp part takes it.
// L, sunLight: toward the sun and its light (skyLight's), from the caller's params.
// Needs fieldcommon, fieldlamp, lightcards (or cardshadow), skycommon and
// texelkey before it: texellamp.slang, rig.slang lightMain (render/mirrors.h).
static bool gMirrorSunGathered = true;  // false: Tier A's traced sun (texelgi.slang mirrorSplatMain) stands in for it
float3 mirrorLightAt(float3 c, float3 n, float3 nS, bool cardsOn, float3 L, float sunLight) {
  const uint count = uint(mirrors[0].x);
  float3 sum = float3(0.0, 0.0, 0.0), lamps = float3(0.0, 0.0, 0.0);
  if (count == 0u) return sum;
  const int3 tiles = fieldTileCount();
  const int steps = (tiles.x + tiles.y + tiles.z) * kFieldVoxels;
  const float voxel = asfloat(fieldTiles[3]);
  const float R = asfloat(fieldTiles[9]);
  const float3 o = fieldSunOrigin(c, n);
  for (uint r = 0u; r < count; ++r) {
    const MirrorRect m = mirrorRect(r);
    if ((c[m.axis] - m.plane) * m.n[m.axis] <= 1e-3) continue;  // behind it, or on it
    if (gMirrorSunGathered && (m.mask & kMirrorSunBit) != 0u && sunLight > 0.0 && all(c >= m.lo) && all(c <= m.hi)) {
      const float3 D = L - m.n * (2.0 * dot(L, m.n));
      const float facing = dot(nS, D);
      float t;
      if (facing > 0.0 && dot(n, D) > 0.0 && mirrorCross(m, c, D, t) && t < kMirrorReach) {
        float3 w = mirrorSent(m, c + D * t, D, R * t, 0u);
        w += mirrorBackGlare(m, c + D * t, D, w);
        if (any(w > 1e-4)) {
          float3 vis = float3(1.0, 1.0, 1.0);
          const float len = t / voxel - 2.0;
          if (len > 0.0) {
            const FieldHit h = fieldMarch(o, D, len, steps, tiles, R, false, false, true);
            vis = h.hit ? float3(0.0, 0.0, 0.0) : h.tint * (h.pass * saturate(h.vis));
          }
          if (cardsOn && any(vis > 0.0)) vis *= lightCards(c, c + D * t, R * t);
          sum += skyLight(sunLight * facing) * w * vis;
        }
      }
    }
    for (uint j = 0u; j < kMirrorLights; ++j) {
      if ((m.mask & (1u << j)) == 0u) continue;
      const int li = mirrorLightRow(j);
      if (li < 0) continue;
      const float4 a = fieldLampList[1 + 3 * li], b = fieldLampList[2 + 3 * li];
      float3 image = a.xyz;
      image[m.axis] = 2.0 * m.plane - image[m.axis];
      const float3 to = image - c;
      const float dist = max(length(to), 1e-4);
      if (dist >= b.w) continue;
      const float3 D = to / dist;
      const float facing = dot(nS, D);
      float t;
      if (facing <= 0.0 || dot(n, D) <= 0.0 || !mirrorCross(m, c, D, t) || t >= dist) continue;
      const float slope = a.w / dist;
      float3 w = mirrorSent(m, c + D * t, D, slope * t, 2u + 2u * j);
      w += mirrorBackGlare(m, c + D * t, D, w);
      if (!any(w > 1e-4)) continue;
      float3 vis = float3(1.0, 1.0, 1.0);
      const float len = t / voxel - 2.0;
      if (len > 0.0) {
        const FieldHit h = fieldMarch(o, D, len, steps, tiles, slope, false, false, true);
        vis = h.hit ? float3(0.0, 0.0, 0.0) : h.tint * (h.pass * saturate(h.vis));
      }
      if (cardsOn && any(vis > 0.0)) vis *= lightCards(c, c + D * t, slope * t);
      lamps += b.rgb * (fieldLampFalloff(dist, b.w) * facing * mirrorLightWeight(j)) * w * vis;
    }
  }
  return sum + lamps * fieldLampList[0].y;  // the lights' strength (torch_light_b) on theirs only
}
