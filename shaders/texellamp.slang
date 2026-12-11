// --- The visible-texel table's lights: Tier B's torches, a thread a listed texel (texelcache.slang) ---
//
// The shade pass leaves the lights out of a texel's colour and keeps what
// they'd light (its albedo, AO, contact and the aerial's share: the slot's
// lamp part, two words from params.lampAt, the fourth half 1 with the cards);
// here each listed texel takes fieldLampsAt (fieldlamp.slang: the falloff,
// N.L, the cards, each light's shadow, kept in the slot's lanes and
// marched again when its light moved, and the smoke on its way, each frame) times its part into its colour. Before
// the blend (texelsun.slang blendMain), alongside the sun's and sky's marches
// (other words of the slot). Dispatched only while there are lights. With
// PBR (pbr.slang) the texel's surface words give the lights' N.L its bumped
// normal, and their highlights go in the slot's fourth surface word, which
// the blend adds to the colour but not to the light leaving it (GI's).

#include "texelparams.slang"
#include "fieldcommon.slang"
[[vk::binding(25, 0)]] StructuredBuffer<float4> cards;
[[vk::binding(26, 0)]] Texture2DArray<float> sheetDist;
#include "lightcards.slang"
#define FIELD_LAMP_CARDS
#define FIELD_LAMP_CACHE
#include "smokecommon.slang"
#define FIELD_LAMP_SMOKE
#define FIELD_LAMP_PBR
#include "fieldlamp.slang"
#include "skycommon.slang"
#include "mirrorcommon.slang"


[shader("compute")]
[numthreads(64, 1, 1)]
void lampMain(uint3 id: SV_DispatchThreadID) {
  if (id.x >= list[0]) return;
  const uint e = 8u + id.x * 5u;
  const uint slot = list[e];
  const uint pa = params.lampAt + slot * 2u;
  const uint p0 = table[texelRemap(pa, TEXEL_SLOTS)], p1 = table[texelRemap(pa + 1u, TEXEL_SLOTS)];
  const float3 part = float3(halfValue(p0 & 0xFFFFu), halfValue(p0 >> 16), halfValue(p1 & 0xFFFFu));
  const float3 c = float3(asfloat(list[e + 1u]), asfloat(list[e + 2u]), asfloat(list[e + 3u]));
  const uint w = list[e + 4u];
  const float3 n = normalize(float3(snormOf(w), snormOf(w >> 8), snormOf(w >> 16)));
  gLampSlot = slot;
  const uint sa = (params.mask + 1u) * 28u + slot * 4u;
  if ((params.flags & 32u) != 0u) gLampPbr = pbrFromBits(table[texelRemap(sa, TEXEL_SLOTS)], table[texelRemap(sa + 1u, TEXEL_SLOTS)], n, normalize(sky.camera.xyz - c));
  // Every listed texel, lit or not: a lane out of its light's reach is emptied (fieldlamp.slang).
  float3 lamp = fieldLampList[0].x > 0.5 ? fieldLampsAt(c, n, (p1 >> 16) != 0u) : float3(0.0, 0.0, 0.0);
  if (gLampPbr.on) table[texelRemap(sa + 3u, TEXEL_SLOTS)] = rgbBits(gLampSpec);  // the highlights (not the sprites' contact shade: the part has it folded in)
  // The mirror light (mirrorcommon.slang); pbr_view mirror shows it alone, as the light on albedo 0.5 grey (texelsun.slang blendMain).
  const float3 mirrored = any(part > 0.0) || (params.flags & kMirrorViewFlag) != 0u
                              ? mirrorLightAt(c, n, gLampPbr.on ? gLampPbr.n : n, (p1 >> 16) != 0u, params.sun.xyz, params.sunLight)
                              : float3(0.0, 0.0, 0.0);
  if ((params.flags & kMirrorViewFlag) != 0u) {
    table[texelRemap(sa + 3u, TEXEL_SLOTS)] = rgbBits(mirrored * (0.5 / kPbrPi));
    return;
  }
  lamp += mirrored;
  if (!any(lamp > 0.0) || !any(part > 0.0)) return;
  const uint d = params.data + slot * 4u;
  const uint w0 = table[texelRemap(d, TEXEL_SLOTS)], w1 = table[texelRemap(d + 1u, TEXEL_SLOTS)];
  const float3 base = float3(halfValue(w0 & 0xFFFFu), halfValue(w0 >> 16), halfValue(w1 & 0xFFFFu)) + part * lamp;
  table[texelRemap(d, TEXEL_SLOTS)] = halfBits(base.r) | (halfBits(base.g) << 16);
  table[texelRemap(d + 1u, TEXEL_SLOTS)] = halfBits(base.b) | (w1 & 0xFFFF0000u);
}

// Tier B's glass (terrain.slang fsShadeGlass lists the nearest glass's
// texels from params.giPad: 5 words a texel, the cards' bit 24 in the
// normal's): its lights a thread a texel, at the texel's centre as the glass's
// draw takes them (the lanes kept in the slot; the centre ray's glass and
// leaves, as the draw's: no disc), into the slot's data words for every pixel
// of it: the lights (rgb halves), their highlights (rgb halves), the frame's
// tag + 1 (render/terrain.h kClaimTagMask); and its sun through the field and
// the smoke in its light word (R11G11B10; the slot isn't listed: unused else).
static const uint kGlassMost = 65536;  // terrain.slang's
[shader("compute")]
[numthreads(64, 1, 1)]
void glassLampMain(uint3 id: SV_DispatchThreadID) {
  const uint at = params.giPad;
  if (id.x >= min(list[at], kGlassMost)) return;
  const uint e = at + 8u + id.x * 5u;
  const uint slot = list[e];
  const float3 c = float3(asfloat(list[e + 1u]), asfloat(list[e + 2u]), asfloat(list[e + 3u]));
  const uint w = list[e + 4u];
  const float3 n = normalize(float3(snormOf(w), snormOf(w >> 8), snormOf(w >> 16)));
  gLampSlot = slot;
  gLampDisc = false;
  const uint sa = (params.mask + 1u) * 28u + slot * 4u;
  if ((params.flags & 32u) != 0u) gLampPbr = pbrFromBits(table[texelRemap(sa, TEXEL_SLOTS)], table[texelRemap(sa + 1u, TEXEL_SLOTS)], n, normalize(sky.camera.xyz - c));
  float3 lamp = float3(0.0, 0.0, 0.0), spec = float3(0.0, 0.0, 0.0);
  if (fieldLampList[0].x > 0.5) {
    lamp = fieldLampsAt(c, n, (w >> 24) != 0u);
    if (gLampPbr.on) spec = gLampSpec;
  }
  // The sun as the draw takes it (terrain.slang shade: the field's, through the smoke; the cards it adds itself).
  const float3 L = params.sun.xyz;
  float3 sun = float3(0.0, 0.0, 0.0);
  if (dot(n, L) > 0.0 && L.y > 0.0) sun = fieldSun(c, n, L) * smokeSun(c, L);
  table[texelRemap(params.data / 4u * 20u + slot, TEXEL_SLOTS)] = rgbBits(sun);
  const uint d = params.data + slot * 4u;
  table[texelRemap(d, TEXEL_SLOTS)] = halfBits(lamp.r) | (halfBits(lamp.g) << 16);
  table[texelRemap(d + 1u, TEXEL_SLOTS)] = halfBits(lamp.b) | (halfBits(spec.r) << 16);
  table[texelRemap(d + 2u, TEXEL_SLOTS)] = halfBits(spec.g) | (halfBits(spec.b) << 16);
  table[texelRemap(d + 3u, TEXEL_SLOTS)] = (params.frame & 511u) + 1u;
}
