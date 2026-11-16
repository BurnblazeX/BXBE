#pragma once
// --- A light's drawn share at a distance (world/lights.h Light::drawnAt) ---
//
// Included by boxlight.slang (the walks) and lightread.slang (the cards'
// test). The lights' list: [0] x how many, y bright light's irradiance, z the
// blend between the bands, w the fade at the edge (cells); then two each: xyz
// where (light cell coordinates), w the bright reach; rgb the colour, w the
// whole reach (cells).

static const float kDimLevel = 0.5;  // dim light's share of bright

// 1 in bright light, kDimLevel in dim, blended across the bright reach over
// blend, faded to 0 over the last fade of the reach; d, the reaches, blend
// and fade in cells.
float lampBand(float d, float bright, float reach, float blend, float fade) {
  if (d >= reach) return 0.0;
  const float band = lerp(1.0, kDimLevel, smoothstep(bright - blend * 0.5, bright + blend * 0.5, d));
  return band * (1.0 - smoothstep(reach - fade, reach, d));
}
