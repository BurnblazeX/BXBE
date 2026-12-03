#pragma once

// --- A texel's key in the visible-texel table (texelcache.slang), and its face's code ---
#include "scale.slang"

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
