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
};
[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(0, 0)]] Texture2D<uint2> keys;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> table;  // keys: check, claim, seen, rays (4 a slot); then data
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> pixelSlot;

static const uint kNoSlot = 0xFFFFFFFFu;
static const int kProbes = 128;

// One key's slot (kNoSlot when the probes run out), the check written or found.
uint findSlot(uint2 key) {
  for (int i = 0; i < kProbes; ++i) {
    const uint s = (key.x + uint(i)) & params.mask;
    uint was;
    InterlockedCompareExchange(table[s * 4u], 0u, key.y, was);
    if (was == 0u || was == key.y) {
      table[s * 4u + 2u] = params.frame;
      return s;
    }
  }
  return kNoSlot;
}

// A thread a 2 x 2 block of pixels: they nearly always share a texel, so a
// key is looked up and claimed once (by the block's lowest pixel with it).
[shader("compute")]
[numthreads(8, 8, 1)]
void insertMain(uint3 id: SV_DispatchThreadID) {
  const uint2 base = id.xy * 2u;
  if (base.x >= params.width || base.y >= params.height) return;
  uint2 lastKey = uint2(0u, 0u);
  uint lastSlot = kNoSlot;
  for (uint k = 0u; k < 4u; ++k) {
    const uint2 at = base + uint2(k & 1u, k >> 1);
    if (at.x >= params.width || at.y >= params.height) continue;
    const uint pixel = at.y * params.width + at.x;
    const uint2 key = keys.Load(int3(at, 0));
    uint slot = kNoSlot;
    if (key.y != 0u) {
      if (all(key == lastKey)) {
        slot = lastSlot;  // claimed already by a lower pixel of this block
      } else {
        slot = findSlot(key);
        if (slot != kNoSlot) InterlockedMax(table[slot * 4u + 1u], ~pixel);
        lastKey = key;
        lastSlot = slot;
      }
    }
    pixelSlot[pixel] = slot;
  }
}

// A thread a slot, before the insert: its claim emptied; the slot emptied if
// it hasn't been seen for params.keep frames (the lights' shadows and the
// sky it kept too: fieldlamp.slang, texelsun.slang); its rays forgotten on a restart.
[shader("compute")]
[numthreads(256, 1, 1)]
void evictMain(uint3 id: SV_DispatchThreadID) {
  const uint s = id.x;
  if (s > params.mask) return;
  table[s * 4u + 1u] = 0u;
  const uint check = table[s * 4u];
  if (check == 0u) return;
  if (params.frame - table[s * 4u + 2u] > params.keep) {
    table[s * 4u] = 0u;
    table[s * 4u + 3u] = 0u;
    for (uint i = 0u; i < 4u; ++i) table[params.lamps + s * 4u + i] = 0u;
    for (uint i = 0u; i < 4u; ++i) table[params.lampsHi + s * 4u + i] = 0u;
    for (uint i = 0u; i < 4u; ++i) table[params.lamps + (params.mask + 1u) * 4u + s * 4u + i] = 0u;  // the sky's
    table[(params.mask + 1u) * 23u + s] = 0u;  // GI's bounce, eased (texelsun.slang blendMain)
  } else if (params.restart != 0u) {
    table[s * 4u + 3u] = 0u;
  }
}
