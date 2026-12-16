// --- The sprites' shadows from the lights, through cards (terrain.slang's header has the why) ---
//
// Tier C's, from the sun and the lights both, are laid into the box light's
// cells instead (boxlight.slang cardMain, lampCardMain), so a pixel reads
// them with the rest.
//
// Included by terrain.slang and model.slang; the sun's direction L (toward
// it) comes in from their push constants.

#include "lightread.slang"

// The sprite sheets (sprite.slang has the frame layout) and this frame's shadow
// cards: [0].x the count, then per card (feet xyz, world facing or -1) and (layer, column, row the sun
// sees, feet's pixel row).
[[vk::binding(4, 0)]] Texture2DArray<float4> sheets;
[[vk::binding(5, 0)]] StructuredBuffer<float4> cards;
// kPixelsPerMetre: scale.slang

// Tier B's sun (the field's, kFieldSun): what the cards leave of it at p, a
// texel's centre, 0 to 1. Each card upright at the feet, facing the sun, its
// frame as the sun sees it (boxlight.slang cardShades), hit analytically
// (WebBXB core/cards.js): one plane a card, no march. Softened as the cone
// is, min(d / (R t)): d the hit's distance to the frame's silhouette (the
// sheets' distances, binding 23, past the frame's edge as far again), t the
// ray's length to the card, R the cone's radius a metre, R t capped at capM.
// Then the rigs' boxes (rigshadow.slang rigSoft), the same cone, along the
// sun 64 m.
[[vk::binding(23, 0)]] Texture2DArray<float> sheetDist;  // quarter pixels, 1 = 255 of them

#include "lightcards.slang"

float sunCards(float3 p, float R, float capM) {
  const float3 L = params.sun.xyz;
  float vis = cards[0].z > 0.5 ? rigSoft(p, L, 64.0, R, capM) : 1.0;
  const float flat = length(L.xz);
  if (flat < 1e-3 || vis <= 0.0) return vis;  // straight overhead, a card has no shadow
  const float3 toward = float3(L.x, 0.0, L.z) / flat;
  const float3 right = float3(toward.z, 0.0, -toward.x);
  const float size = kFrame / kPixelsPerMetre;
  const int count = int(cards[0].x);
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
