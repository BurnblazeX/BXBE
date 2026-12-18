// --- The visible-texel table's insert (texelcache.slang has the whole) ---
//
// A thread a pixel: its key (the key pass's target) into the table, linear
// probing from the first hash's home, kProbes at most; the check written into
// an empty slot or found there, and the frame it was last seen. The lowest
// pixel index claims the slot: its claim word holds the pixel inverted, the
// most of them (claims are emptied a frame, evictMain).
//
// The table lasts from frame to frame (the sun's rays keep their history in
// it, texelsun.slang): evictMain empties a slot not seen for params.keep
// frames, and every slot's claim. A live key past one emptied is lost to its
// probes and put in again, history and all gone: only rays, not the look.

struct Params {
  uint width, height, mask, frame;  // the picture; the table's slots less one (a power of two); a count of frames
  uint keep, restart, lamps, lampsHi;  // frames a slot stays unseen; 1: every slot's rays forgotten; where the lights' shadows start (lanes 0-3, 4-7)
  uint full, first;  // evictMain: 1 every slot (claims emptied too), else only the slots from first (a slice)
  uint glass, missAt;  // insertMain: 1 the nearest glass's keys too (binding 3), their pixels' slots from 2 x slots;
                       // where in pixelSlot the keys that found no slot are counted (render/texel_cache.cpp: the table too full)
};
[[vk::push_constant]] ConstantBuffer<Params> params;
#include "texelslot.slang"
#define TEXEL_SLOTS (params.mask + 1u)
[[vk::binding(0, 0)]] Texture2D<uint2> keys;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> table;  // keys: check, claim, seen, rays (4 a slot); then data
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> pixelSlot;
[[vk::binding(3, 0)]] Texture2D<uint2> glassKeys;  // the nearest translucent face's texel a pixel (0 none: terrain.slang fsKeyGlass)

static const uint kNoSlot = 0xFFFFFFFFu;
static const int kProbes = 128;

// One key's slot (kNoSlot when the probes run out), the check written or found.
uint findSlot(uint2 key) {
  for (int i = 0; i < kProbes; ++i) {
    const uint s = (key.x + uint(i)) & params.mask;
    uint was;
    InterlockedCompareExchange(table[texelRemap(s * 4u, TEXEL_SLOTS)], 0u, key.y, was);
    if (was == 0u || was == key.y) {
      table[texelRemap(s * 4u + 2u, TEXEL_SLOTS)] = params.frame;
      return s;
    }
  }
  return kNoSlot;
}

// A 2 x 2 block's keys into the table, their pixels' slots from offset. A
// claim takes the pixel's own index, the glass's too: the glass key pass keys
// only a glass face's see-through texels and the key pass the rest, so no slot
// is claimed by both (and the glass's from 2 x slots would pass the claims' 2^23).
void insertBlock(Texture2D<uint2> from, uint2 base, uint offset) {
  uint2 lastKey = uint2(0u, 0u);
  uint lastSlot = kNoSlot;
  for (uint k = 0u; k < 4u; ++k) {
    const uint2 at = base + uint2(k & 1u, k >> 1);
    if (at.x >= params.width || at.y >= params.height) continue;
    const uint own = at.y * params.width + at.x, pixel = offset + own;
    const uint2 key = from.Load(int3(at, 0));
    uint slot = kNoSlot;
    if (key.y != 0u) {
      if (all(key == lastKey)) {
        slot = lastSlot;  // claimed already by a lower pixel of this block
      } else {
        slot = findSlot(key);
        if (slot != kNoSlot) InterlockedMax(table[texelRemap(slot * 4u + 1u, TEXEL_SLOTS)], texelClaim(own, params.frame));
        else InterlockedAdd(pixelSlot[params.missAt], 1u);
        lastKey = key;
        lastSlot = slot;
      }
    }
    pixelSlot[pixel] = slot;
  }
}

// A thread a 2 x 2 block of pixels: they nearly always share a texel, so a
// key is looked up and claimed once (by the block's lowest pixel with it).
[shader("compute")]
[numthreads(8, 8, 1)]
void insertMain(uint3 id: SV_DispatchThreadID) {
  const uint2 base = id.xy * 2u;
  if (base.x >= params.width || base.y >= params.height) return;
  insertBlock(keys, base, 0u);
  if (params.glass != 0u) insertBlock(glassKeys, base, 2u * (params.mask + 1u));
}

// A thread a slot, before the insert: its claim emptied; the slot emptied if
// it hasn't been seen for params.keep frames (the lights' shadows and the
// sky it kept too: fieldlamp.slang, texelsun.slang); its rays forgotten on a restart.
[shader("compute")]
[numthreads(256, 1, 1)]
void evictMain(uint3 id: SV_DispatchThreadID) {
  const uint s = params.first + id.x;
  if (s > params.mask) return;
  if (params.full != 0u) table[texelRemap(s * 4u + 1u, TEXEL_SLOTS)] = 0u;
  const uint check = table[texelRemap(s * 4u, TEXEL_SLOTS)];
  if (check == 0u) return;
  if (params.frame - table[texelRemap(s * 4u + 2u, TEXEL_SLOTS)] > params.keep) {
    table[texelRemap(s * 4u, TEXEL_SLOTS)] = 0u;
    table[texelRemap(s * 4u + 3u, TEXEL_SLOTS)] = 0u;
    for (uint i = 0u; i < 4u; ++i) table[texelRemap(params.lamps + s * 4u + i, TEXEL_SLOTS)] = 0u;
    for (uint i = 0u; i < 4u; ++i) table[texelRemap(params.lampsHi + s * 4u + i, TEXEL_SLOTS)] = 0u;
    for (uint i = 0u; i < 4u; ++i) table[texelRemap(params.lamps + (params.mask + 1u) * 4u + s * 4u + i, TEXEL_SLOTS)] = 0u;  // the sky's
    table[texelRemap((params.mask + 1u) * 23u + s, TEXEL_SLOTS)] = 0u;  // GI's bounce, eased (texelsun.slang blendMain)
    table[texelRemap((params.mask + 1u) * 32u + s * 4u + 3u, TEXEL_SLOTS)] = 0u;  // the lobe's history (texelgi.slang reflectResolveMain)
    table[texelRemap((params.mask + 1u) * 16u + s, TEXEL_SLOTS)] = 0u;  // the glass's tint, or a glass texel's trace's tag
    table[texelRemap((params.mask + 1u) * 17u + s * 2u, TEXEL_SLOTS)] = 0u;  // the lights
    table[texelRemap((params.mask + 1u) * 17u + s * 2u + 1u, TEXEL_SLOTS)] = 0u;
    table[texelRemap((params.mask + 1u) * 4u + s * 4u + 3u, TEXEL_SLOTS)] = 0u;  // a glass texel's lights' tag
    uint words, stride;
    table.GetDimensions(words, stride);
    const bool block = words > 46u * (params.mask + 1u);
    if (block) table[texelBlockAt(s, params.mask + 1u)] = 0u;  // not put together yet
    {  // Tier A's traced mirror light: nothing kept (texelslot.slang texelMirrorAt)
      const uint ma = texelMirrorAt(s, params.mask + 1u, block);
      for (uint i = 0u; i < 5u; ++i) table[ma + i] = 0u;
    }
    table[texelRemap((params.mask + 1u) * 20u + s, TEXEL_SLOTS)] = 0u;  // its light: a new texel's starts at its base (texelcache.slang texelStore)
  } else if (params.restart != 0u) {
    table[texelRemap(s * 4u + 3u, TEXEL_SLOTS)] = 0u;
  }
}
