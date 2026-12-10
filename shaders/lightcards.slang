#pragma once

// --- What the sprites' cards leave of a light (cardshadow.slang, texellamp.slang) ---
//
// The includer declares the frame's cards (StructuredBuffer<float4> cards:
// [0].x the count, then per card (feet xyz, world facing or -1) and (layer,
// column, row the sun sees, feet's pixel row)) and the sheets' silhouette
// distances (Texture2DArray<float> sheetDist), at its own bindings; the rigs'
// boxes ride after the cards (rigshadow.slang).
#include "scale.slang"
#include "rigshadow.slang"

static const float kFrame = 32.0;
static const float kCardPi = 3.14159265;
static const int kRowFor[4] = {0, 3, 2, 1};  // render/sprites.cpp lpcRow: a facing on screen, LPC's row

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

// Tier B's lights (fieldlamp.slang): what the cards leave at p of a flame at
// q, radius r (metres). Each card upright at its feet, turned to the light,
// showing the row it sees (as lampCards), hit analytically, softened as
// sunCards: the cone from p to the flame is r t wide at the card, t the share
// of the way there. Then the rigs' boxes (rigshadow.slang rigSoft), the same cone.
float lightCards(float3 p, float3 q, float r) {
  const int count = int(cards[0].x);
  const float size = kFrame / kPixelsPerMetre;
  const float3 dir = q - p;
  float vis = 1.0;
  for (int c = 0; c < count; ++c) {
    const float4 feet = cards[1 + 2 * c];
    const float4 frame = cards[2 + 2 * c];
    const float2 to = q.xz - feet.xz;
    const float flat = length(to);
    if (flat < 1e-3) continue;
    const float3 toward = float3(to.x, 0.0, to.y) / flat;
    const float3 right = float3(toward.z, 0.0, -toward.x);
    const float denom = dot(dir, toward);
    if (abs(denom) < 1e-6) continue;
    const float t = dot(feet.xyz - p, toward) / denom;
    if (t <= 0.0 || t >= 1.0) continue;
    const float width = max(r * t, 1e-4) * kPixelsPerMetre;  // the penumbra, pixels
    const float3 hit = p + dir * t;
    const float u = dot(hit - feet.xyz, right) / size + 0.5;
    const float v = (hit.y - feet.y) / size + (kFrame - frame.w) / kFrame;
    const float2 at = float2(u, 1.0 - v) * kFrame;
    if (any(at < -width) || any(at > kFrame + width)) continue;
    int row = int(frame.z);
    if (feet.w >= 0.0) {
      const int turn = int(round(atan2(to.x, to.y) / (kCardPi * 0.5)));
      row = kRowFor[(((int(feet.w) + turn) % 4) + 4) % 4];
    }
    const float d = cardDistance(int(frame.x), int2(int(frame.y), row) * int(kFrame), at);
    vis = min(vis, saturate((d - 0.5) / width));
    if (vis <= 0.0) return 0.0;
  }
  if (cards[0].z > 0.5) {
    const float len = length(dir);
    if (len > 1e-4) vis = min(vis, rigSoft(p, dir / len, len, r / len, r));
  }
  return vis;
}
