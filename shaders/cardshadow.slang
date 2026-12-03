// --- The sprites' shadows from the lights, through cards (terrain.slang's header has the why) ---
//
// Their shadows from the sun are laid into the box light's cells instead
// (boxlight.slang cardMain), so a pixel reads them with the rest.
//
// Included by terrain.slang and model.slang; the sun's direction L (toward
// it) comes in from their push constants.

#include "lightread.slang"

// The sprite sheets (sprite.slang has the frame layout) and this frame's shadow
// cards: [0].x the count, then per card (feet xyz, world facing or -1) and (layer, column, row the sun
// sees, feet's pixel row).
[[vk::binding(4, 0)]] Texture2DArray<float4> sheets;
[[vk::binding(5, 0)]] StructuredBuffer<float4> cards;
static const float kFrame = 32.0;
// kPixelsPerMetre: scale.slang
static const float kCardPi = 3.14159265;

// Tier B's sun (the field's, kFieldSun): what the cards leave of it at p, a
// texel's centre, 0 to 1. Each card upright at the feet, facing the sun, its
// frame as the sun sees it (boxlight.slang cardShades), hit analytically
// (WebBXB core/cards.js): one plane a card, no march. Softened as the cone
// is, min(d / (R t)): d the hit's distance to the frame's silhouette (the
// sheets' distances, binding 23, past the frame's edge as far again), t the
// ray's length to the card, R the cone's radius a metre, R t capped at capM.
[[vk::binding(23, 0)]] Texture2DArray<float> sheetDist;  // quarter pixels, 1 = 255 of them

// The silhouette's distance at q (frame pixels, continuous; rows top-down),
// in pixels: bilinear inside the frame, plus how far q is outside it.
float cardDistance(int layer, int2 frameAt, float2 q) {
  const float2 c = clamp(q, float2(0.5, 0.5), float2(kFrame - 0.5, kFrame - 0.5));
  const float2 g = c - 0.5;
  const int2 i = int2(floor(g));
  const float2 f = g - float2(i);
  const int hi = int(kFrame) - 1;
  const float a = sheetDist.Load(int4(frameAt + min(i, hi), layer, 0));
  const float b = sheetDist.Load(int4(frameAt + min(i + int2(1, 0), hi), layer, 0));
  const float d = sheetDist.Load(int4(frameAt + min(i + int2(0, 1), hi), layer, 0));
  const float e = sheetDist.Load(int4(frameAt + min(i + int2(1, 1), hi), layer, 0));
  return lerp(lerp(a, b, f.x), lerp(d, e, f.x), f.y) * (255.0 / 4.0) + length(q - c);
}

float sunCards(float3 p, float R, float capM) {
  const float3 L = params.sun.xyz;
  const float flat = length(L.xz);
  if (flat < 1e-3) return 1.0;  // straight overhead, a card has no shadow
  const float3 toward = float3(L.x, 0.0, L.z) / flat;
  const float3 right = float3(toward.z, 0.0, -toward.x);
  const float size = kFrame / kPixelsPerMetre;
  const int count = int(cards[0].x);
  float vis = 1.0;
  for (int i = 0; i < count; ++i) {
    const float3 feet = cards[1 + 2 * i].xyz;
    const float4 frame = cards[2 + 2 * i];
    const float t = dot(feet - p, toward) / flat;
    if (t <= 0.0) continue;
    const float width = max(min(R * t, capM), 1e-4) * kPixelsPerMetre;  // the penumbra, pixels
    const float u = dot(p - feet, right) / size + 0.5;
    const float v = (p.y + L.y * t - feet.y) / size + (kFrame - frame.w) / kFrame;
    const float2 q = float2(u, 1.0 - v) * kFrame;
    if (any(q < -width) || any(q > kFrame + width)) continue;
    const float d = cardDistance(int(frame.x), int2(int(frame.y), int(frame.z)) * int(kFrame), q);
    vis = min(vis, saturate((d - 0.5) / width));
    if (vis <= 0.0) break;
  }
  return vis;
}

// The sprites' contact AO (WebBXB's createSpriteAOTSL): a soft disc on the
// ground under each sprite's feet, radius half its body's width ([0].y, in
// pixels): a flat core to kContactCore of it, then a fade to its edge and
// with height above the feet. Analytic: no field, no marches. p is a texel's
// centre, so it lands in whole texels. Multiplied, so two sprites close
// together darken together. It scales all the light, not just the ambient
// as WebBXB's did: on the ambient alone it vanished in the sun.
static const float kContactStrength = 0.45;
static const float kContactCore = 0.4;
float spriteContact(float3 p) {
  const int count = int(cards[0].x);
  const float radius = max(cards[0].y, 1.0) / kPixelsPerMetre;
  float ao = 1.0;
  for (int i = 0; i < count; ++i) {
    const float3 feet = cards[1 + 2 * i].xyz;
    const float above = p.y - feet.y;
    if (above < -0.05) continue;  // below the feet: a floor under this one
    const float r = length(p.xz - feet.xz);
    ao *= 1.0 - kContactStrength * (1.0 - smoothstep(kContactCore * radius, radius, r)) * (1.0 - smoothstep(0.0, radius, max(above, 0.0)));
  }
  return ao;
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

// The four light-cell centres nearest p in the layer in front of the face
// (n its normal), in world metres, and the weights the box light's filtered
// read gives them: the taps both card tests blend.
void cellTaps(float3 p, float3 n, out float3 q[4], out float wt[4]) {
  const float3 u = cellAt(p + n * (0.5 / grid.origin.w));
  const float3 an = abs(n);
  const int axis = an.x >= an.y && an.x >= an.z ? 0 : (an.y >= an.z ? 1 : 2);
  const int t1 = axis == 0 ? 1 : 0, t2 = axis == 2 ? 1 : 2;
  const float3 base = floor(u);
  const float3 w = u - base;
  for (int k = 0; k < 4; ++k) {
    float3 c = base;
    c[axis] = round(u[axis]);
    c[t1] += float(k & 1);
    c[t2] += float(k >> 1);
    wt[k] = ((k & 1) != 0 ? w[t1] : 1.0 - w[t1]) * ((k >> 1) != 0 ? w[t2] : 1.0 - w[t2]);
    q[k] = (c + grid.origin.xyz) / grid.origin.w;
  }
}

// What's left of the lights' read at a face past the cards: per channel, the
// brightest light no card blocks over the brightest of all that reach it. On
// the box light's scale, from the four taps, blended. For each light, each
// card turned to face THAT light, showing the row it sees (worked out once a
// card, not a tap); solid where the tap's ray to the light meets it.
static const int kRowFor[4] = {0, 3, 2, 1};  // render/sprites.cpp lpcRow: a facing on screen, LPC's row
float3 lampCards(float3 p, float3 n) {
  const int count = int(lamps[0].x);
  const int cardCount = int(cards[0].x);
  const float size = kFrame / kPixelsPerMetre;
  float3 q[4];
  float wt[4];
  bool tapped = false;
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
    if (!tapped) {
      cellTaps(p, n, q, wt);
      tapped = true;
    }
    bool shut[4] = {wt[0] <= 0.0, wt[1] <= 0.0, wt[2] <= 0.0, wt[3] <= 0.0};
    for (int c = 0; c < cardCount; ++c) {
      const float4 feet = cards[1 + 2 * c];
      const float4 frame = cards[2 + 2 * c];
      const float2 to = L.xz - feet.xz;
      const float flat = length(to);
      if (flat < 1e-3) continue;
      const float3 toward = float3(to.x, 0.0, to.y) / flat;
      const float3 right = float3(toward.z, 0.0, -toward.x);
      // The row the light sees: as lpcRow takes the sun's quarter.
      int row = int(frame.z);
      if (feet.w >= 0.0) {
        const int turn = int(round(atan2(to.x, to.y) / (kCardPi * 0.5)));
        row = kRowFor[(((int(feet.w) + turn) % 4) + 4) % 4];
      }
      const float lift = (kFrame - frame.w) / kFrame;
      for (int k = 0; k < 4; ++k) {
        if (shut[k]) continue;
        const float3 dir = L - q[k];
        const float denom = dot(dir, toward);
        if (abs(denom) < 1e-6) continue;
        const float t = dot(feet.xyz - q[k], toward) / denom;
        if (t <= 0.0 || t >= 1.0) continue;
        const float3 hit = q[k] + dir * t;
        const float u = dot(hit - feet.xyz, right) / size + 0.5;
        const float vv = (hit.y - feet.y) / size + lift;
        if (u < 0.0 || u >= 1.0 || vv < 0.0 || vv >= 1.0) continue;
        const int2 pixel = int2(floor(float2(u, 1.0 - vv) * kFrame));
        const int2 at = int2(int(frame.y), row) * int(kFrame) + clamp(pixel, 0, int(kFrame) - 1);
        if (sheets.Load(int4(at, int(frame.x), 0)).a >= 0.5) shut[k] = true;
      }
    }
    float seen = 0.0;
    for (int k = 0; k < 4; ++k) {
      if (wt[k] > 0.0 && !shut[k]) seen += wt[k];
    }
    open = max(open, v * seen);
  }
  return float3(all.x > 0.0 ? open.x / all.x : 1.0, all.y > 0.0 ? open.y / all.y : 1.0, all.z > 0.0 ? open.z / all.z : 1.0);
}
