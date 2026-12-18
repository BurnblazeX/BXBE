#pragma once

// --- The texel table's words, a slot's kept together (texelcache.slang has the layout) ---
//
// The shaders address the table as if each kind of word had its own run of
// slots (the layout texelcache.slang describes: the keys at 0, 4 a slot; the
// data from 4 x slots, 4 a slot; the lights' lanes from 8 x slots; ... PBR's
// surface from 28 x slots). texelRemap turns such an address into where the
// word really is: the keys stay as they are (the insert's probes walk them),
// and every other word of a slot is in one block of 28 from 4 x slots, so a
// texel's words share a few cache lines, not one each (the shade pass wrote
// eleven runs a texel, and the writes, not the shading, were most of its
// time). In the block, the words the shade pass writes come first, together:
// the data, the surface (its fourth the lights' part), the view's parts; then the rays'.
//   run (x slots)  words a slot  at in the block
//   4  data          4            0
//   28 surface       4            4
//   21 view's parts  2            8
//   17 the lights    2            10
//   20 light         1            12
//   12 sky           4            13
//   16 glass tint    1            17
//   19 smoke's sky   1            18
//   23 GI's bounce   1            19
//   8  lanes 0-3     4            20
//   24 lanes 4-7     4            24
//   32 the lobe      4            28   (texelgi.slang reflectMain / reflectResolveMain)
// After every slot's block, a word a slot more: what its reflection's rays hit (texelLobeHitAt; texelparams.slang).
// texel_quality medium and low: ten more a slot after all those (kSlotBytes' rest, TexelCache::slotBytes),
// not in the block, at texelBlockAt: what texelread.slang makes a key's block's light a texel's own again
// with (texelsun.slang blendMain writes them, 0 its mark: texelcache.slang texelFresh):
//   0 the frame it was put together (9 bits), 512 that it was, from 10 how soft its shadow is (4 bits), from
//     14 the way its ambient comes from (octByte), bit 30 a debug view's colour (drawn as it is), 31 that the rest are there
//   1 the sun's visibility at its corners, a byte each (-a -b, +a -b, -a +b, +a +b)
//   2 the lights at its corners and its middle over their most (6 bits each), 3 that most (R11G11B10)
//   4 the way the lights come from (octByte; texellamp.slang)
//   5 what the block reflects, F aside (R11G11B10), 6 the sun's colour on it, its shadow aside (R11G11B10)
//   7, 8 what the cards and the rigs (Bob, who moves) leave of the sun at each of its texels (blockCell's, 6 bits
//     each, five a word; a far block's 2 x 2 or 3 x 3 shares of it; the shade pass's)
//   9 how much of the sun the glass and leaves let through, at its corners and its middle (6 bits each, blockPass)
// slots is a power of two; the runs are 36 words a slot either way (a block of
// 32, 128 bytes: a slot's words share a cache line or two).
static const uint kTexelBlock = 32u;

uint texelLobeHitAt(uint slot, uint slots) { return 36u * slots + slot; }
uint texelBlockAt(uint slot, uint slots) { return 37u * slots + slot * 10u; }
// Tier A's traced mirror light (texelgi.slang mirrorSplatMain, texellamp.slang lampMain): five words a
// slot after all the rest (after the block's ten at texel_quality medium and low: block): what the rays
// left since it was last read (three, fixed point, added atomically), its mean eased (R11G11B10) and the
// frame it was last read (0: a new slot).
uint texelMirrorAt(uint slot, uint slots, bool block) { return (block ? 47u : 37u) * slots + slot * 5u; }
static const float kMirrorSplatScale = 1024.0;  // the added words' fixed point

// A texel of a key's block (2 x 2 on medium, 3 x 3 on low): which of them u (0-1 across it, -a -b first) is in.
uint blockCell(float2 u, uint side) {
  const uint2 k = min(uint2(saturate(u) * float(side)), uint2(side - 1u, side - 1u));
  return k.y * side + k.x;
}
// What glass lets through (up to a caustic's 1.96; 1 exactly) in 6 bits, and back.
uint blockPassBits(float t) { return uint(round(min(sqrt(max(t, 0.0)) * 45.0, 63.0))); }
float blockPass(uint w) { const float v = float(w & 63u) / 45.0; return v * v; }

// A way in two bytes (octahedral), and back.
float2 octByteWrap(float2 v) { return (1.0 - abs(v.yx)) * float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0); }
uint octByte(float3 d) {
  d /= max(abs(d.x) + abs(d.y) + abs(d.z), 1e-6);
  const float2 e = d.z >= 0.0 ? d.xy : octByteWrap(d.xy);
  const uint2 q = uint2(round(saturate(e * 0.5 + 0.5) * 254.0));
  return q.x | (q.y << 8);
}
float3 octByteValue(uint w) {
  const float2 e = float2(float(w & 255u), float((w >> 8) & 255u)) / 127.0 - 1.0;
  float3 d = float3(e, 1.0 - abs(e.x) - abs(e.y));
  if (d.z < 0.0) d.xy = octByteWrap(d.xy);
  return normalize(d);
}

uint texelRemap(uint a, uint slots) {
  if (a < 4u * slots) return a;
  const uint shift = firstbithigh(slots);
  const uint run = a >> shift;
  uint start, wordsShift, at;
  if (run < 16u || run >= 24u) {
    start = run & ~3u;
    wordsShift = 2u;
    at = start == 4u ? 0u : start == 8u ? 20u : start == 12u ? 13u : start == 24u ? 24u : start == 32u ? 28u : 4u;
  } else if (run == 17u || run == 18u) {
    start = 17u;
    wordsShift = 1u;
    at = 10u;
  } else if (run == 21u || run == 22u) {
    start = 21u;
    wordsShift = 1u;
    at = 8u;
  } else {
    start = run;
    wordsShift = 0u;
    at = run == 16u ? 17u : run == 19u ? 18u : run == 20u ? 12u : 19u;
  }
  const uint rel = a - (start << shift);
  const uint slot = rel >> wordsShift;
  return 4u * slots + slot * kTexelBlock + at + (rel - (slot << wordsShift));
}

// A slot's claim: the frame's tag (9 bits) over the pixel inverted (23 bits),
// so the insert's InterlockedMax picks this frame's lowest pixel over any
// claim left from an earlier frame (emptied only when the tag comes round:
// render/terrain.h kClaimTagMask). Pictures under 2^23 pixels (4K fits).
uint texelClaim(uint pixel, uint frame) { return ((frame & 511u) << 23) | (0x7FFFFFu - (pixel & 0x7FFFFFu)); }
