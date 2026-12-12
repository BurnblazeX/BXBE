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
// the data, the surface, the view's parts, the lights' part, the light, the sky.
//   run (x slots)  words a slot  at in the block
//   4  data          4            0
//   28 surface       4            4
//   21 view's parts  2            8
//   17 lights' part  2            10
//   20 light         1            12
//   12 sky           4            13
//   16 glass tint    1            17
//   19 smoke's sky   1            18
//   23 GI's bounce   1            19
//   8  lanes 0-3     4            20
//   24 lanes 4-7     4            24
//   32 the lobe      4            28   (texelgi.slang reflectMain / reflectResolveMain)
// slots is a power of two; the table is 36 words a slot either way (a block of
// 32, 128 bytes: a slot's words share a cache line or two).
static const uint kTexelBlock = 32u;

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
