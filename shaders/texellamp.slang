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

[shader("compute")]
[numthreads(64, 1, 1)]
void lampMain(uint3 id: SV_DispatchThreadID) {
  if (id.x >= list[0]) return;
  const uint e = 8u + id.x * 5u;
  const uint slot = list[e];
  const uint pa = params.lampAt + slot * 2u;
  const uint p0 = table[pa], p1 = table[pa + 1u];
  const float3 part = float3(halfValue(p0 & 0xFFFFu), halfValue(p0 >> 16), halfValue(p1 & 0xFFFFu));
  const float3 c = float3(asfloat(list[e + 1u]), asfloat(list[e + 2u]), asfloat(list[e + 3u]));
  const uint w = list[e + 4u];
  const float3 n = normalize(float3(snormOf(w), snormOf(w >> 8), snormOf(w >> 16)));
  gLampSlot = slot;
  const uint sa = (params.mask + 1u) * 28u + slot * 4u;
  if ((params.flags & 32u) != 0u) gLampPbr = pbrFromBits(table[sa], table[sa + 1u], n, normalize(sky.camera.xyz - c));
  // Every listed texel, lit or not: a lane out of its light's reach is emptied (fieldlamp.slang).
  const float3 lamp = fieldLampsAt(c, n, (p1 >> 16) != 0u);
  if (gLampPbr.on) table[sa + 3u] = rgbBits(gLampSpec);  // the highlights (not the sprites' contact shade: the part has it folded in)
  if (!any(lamp > 0.0) || !any(part > 0.0)) return;
  const uint d = params.data + slot * 4u;
  const uint w0 = table[d], w1 = table[d + 1u];
  const float3 base = float3(halfValue(w0 & 0xFFFFu), halfValue(w0 >> 16), halfValue(w1 & 0xFFFFu)) + part * lamp;
  table[d] = halfBits(base.r) | (halfBits(base.g) << 16);
  table[d + 1u] = halfBits(base.b) | (w1 & 0xFFFF0000u);
}
