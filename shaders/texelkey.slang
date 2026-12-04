#pragma once

// --- A texel's key in the visible-texel table (texelcache.slang), and its face's code ---
#include "scale.slang"

// Halves by integer bit work (f32tof16 would need the 16-bit shader features
// the base path doesn't enable): truncated, no denormals; for colours.
uint halfBits(float f) {
  const uint x = asuint(f);
  const uint sign = (x >> 16) & 0x8000u;
  const int e = int((x >> 23) & 255u) - 112;
  if (e <= 0) return sign;
  if (e >= 31) return sign | 0x7C00u;
  return sign | (uint(e) << 10) | ((x & 0x7FFFFFu) >> 13);
}
float halfValue(uint h) {
  const uint e = (h >> 10) & 31u;
  return e == 0u ? 0.0 : asfloat(((h & 0x8000u) << 16) | ((e + 112u) << 23) | ((h & 1023u) << 13));
}

// A colour (not negative) in one word: R11G11B10, cut from its halves.
uint rgbBits(float3 c) {
  c = max(c, float3(0.0, 0.0, 0.0));
  return ((halfBits(c.r) >> 4) & 2047u) | (((halfBits(c.g) >> 4) & 2047u) << 11) | (((halfBits(c.b) >> 5) & 1023u) << 22);
}
float3 rgbValue(uint w) { return float3(halfValue((w & 2047u) << 4), halfValue(((w >> 11) & 2047u) << 4), halfValue((w >> 22) << 5)); }

uint texelHash(uint3 k, uint face, uint seed) {
  uint h = seed;
  h = (h ^ k.x) * 0x9E3779B1u;
  h = (h ^ (h >> 15) ^ k.y) * 0x85EBCA77u;
  h = (h ^ (h >> 13) ^ k.z) * 0xC2B2AE3Du;
  h = (h ^ (h >> 16) ^ face) * 0x27D4EB2Fu;
  return h ^ (h >> 15);
}

// A texel's key from its centre c (on its face) and its face (0-5 the axis
// faces, 6 a slope's plane; + 8 a model's): the centre on a quarter-texel
// grid, hashed twice. y: never 0 (0 is an empty slot).
uint2 texelKey(float3 c, uint face) {
  const uint3 k = uint3(int3(round(c / (kTexelMetres * 0.25))));
  return uint2(texelHash(k, face, 0x1234567u), texelHash(k, face, 0x89ABCDEu) | 1u);
}

// The face's code for its key: an axis face's (axis * 2, + 1 facing down it), else 6.
uint faceCode(float3 n) {
  const float3 an = abs(n);
  if (max(an.x, max(an.y, an.z)) < 0.99) return 6u;
  const int axis = an.x >= an.y && an.x >= an.z ? 0 : (an.y >= an.z ? 1 : 2);
  return uint(axis * 2) + (n[axis] < 0.0 ? 1u : 0u);
}
