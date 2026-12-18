// --- The visible-texel table's lights: Tier B's torches, a thread a listed texel (texelcache.slang) ---
//
// The shade pass leaves the lights out of a texel's colour and keeps what
// they'd light (its albedo, AO and contact: the slot's fourth surface word);
// here each listed texel takes fieldLampsAt (fieldlamp.slang: the falloff,
// N.L, the cards, each light's shadow, kept in the slot's lanes and
// marched again when its light moved, and the smoke on its way, each time) and
// the mirror light into the slot's two words from params.lampAt: their
// irradiance, and their highlights with PBR (pbr.slang: the texel's surface
// words give the lights' N.L its bumped normal). The blend (texelsun.slang
// blendMain) puts them on the colour, the highlights not in the light leaving
// it (GI's). Alongside the sun's and sky's marches (other words of the slot).
// Dispatched only while there are lights (params.flags 65536).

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


static const float kMirrorSplatEase = 0.06;  // Tier A's traced mirror light: eased a sixteenth a frame (about 30 frames' rays)
[shader("compute")]
[numthreads(64, 1, 1)]
void lampMain(uint3 id: SV_DispatchThreadID) {
  if (id.x >= list[0]) return;
  const uint e = 8u + id.x * 5u;
  const uint slot = list[e];
  const uint pa = params.lampAt + slot * 2u;
  const bool lampCards = (params.flags & 32768u) != 0u && anyCasters();
  const float3 c = float3(asfloat(list[e + 1u]), asfloat(list[e + 2u]), asfloat(list[e + 3u]));
  const uint w = list[e + 4u];
  const float3 n = normalize(float3(snormOf(w), snormOf(w >> 8), snormOf(w >> 16)));
  gLampSlot = slot;
  const uint sa = (params.mask + 1u) * 28u + slot * 4u;
  const float3 part = rgbValue(table[texelRemap(sa + 3u, TEXEL_SLOTS)]);
  if ((params.flags & 32u) != 0u) gLampPbr = pbrFromBits(table[texelRemap(sa, TEXEL_SLOTS)], table[texelRemap(sa + 1u, TEXEL_SLOTS)], n, normalize(sky.camera.xyz - c));
  const bool block = kTexelQuality > 1 && (((w >> 24) >> 5) & 3u) != 0u;
  gLampFlat = block;
  // Every listed texel, lit or not: a lane out of its light's reach is emptied (fieldlamp.slang).
  float3 lamp = fieldLampList[0].x > 0.5 ? fieldLampsAt(c, n, lampCards) : float3(0.0, 0.0, 0.0);
  // The mirror light (mirrorcommon.slang); pbr_view mirror shows it alone, as the light on albedo 0.5 grey (texelsun.slang blendMain).
  float3 traced = float3(0.0, 0.0, 0.0);
#ifdef TIER_A
  // Tier A: the sun's, traced from the mirrors (texelgi.slang mirrorSplatMain) to this texel or the
  // key's block it's in (a farther block, which the rays don't find, keeps the gather): what they
  // left since it was last read, a frame's worth, eased into its mean.
  const uint level = ((w >> 24) >> 5) & 3u;
  if (level == 0u || level == keyLevelMin()) {
    gMirrorSunGathered = false;
    const uint ma = texelMirrorAt(slot, TEXEL_SLOTS, kTexelQuality > 1);
    uint3 got;
    InterlockedExchange(table[ma], 0u, got.x);
    InterlockedExchange(table[ma + 1u], 0u, got.y);
    InterlockedExchange(table[ma + 2u], 0u, got.z);
    const uint last = table[ma + 4u];
    const float frames = last == 0u ? 1.0 : clamp(float(params.frame - last), 1.0, 64.0);
    const float3 now = float3(got) / (kMirrorSplatScale * frames);
    traced = last == 0u ? now : lerp(rgbValue(table[ma + 3u]), now, kMirrorSplatEase);
    table[ma + 3u] = rgbBits(traced);
    table[ma + 4u] = max(params.frame, 1u);
  }
#endif
  const float3 mirrored = traced + (any(part > 0.0) || (params.flags & kMirrorViewFlag) != 0u
                              ? mirrorLightAt(c, n, gLampPbr.on && !block ? gLampPbr.n : n, lampCards, params.sun.xyz, params.sunLight)
                              : float3(0.0, 0.0, 0.0));
  if ((params.flags & kMirrorViewFlag) != 0u) {
    table[texelRemap(pa + 1u, TEXEL_SLOTS)] = rgbBits(mirrored * (0.5 / kPbrPi));
    return;
  }
  table[texelRemap(pa, TEXEL_SLOTS)] = rgbBits(lamp + mirrored);
  if (block) table[texelBlockAt(slot, TEXEL_SLOTS) + 4u] = octByte(gLampWay + n * 1e-6);
  table[texelRemap(pa + 1u, TEXEL_SLOTS)] = gLampPbr.on ? rgbBits(gLampSpec) : 0u;  // (not the sprites' contact shade: the part has it folded in)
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
  table[texelRemap(d + 3u, TEXEL_SLOTS)] = (params.drawn & 511u) + 1u;
}
