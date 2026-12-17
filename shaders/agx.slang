#pragma once

// --- The tone map: AgX with its look (output.slang, bxss.slang) ---

// AgX's matrices (rows here are three.js's columns: mul(v, M)).
static const float3x3 kRec2020ToSrgb = float3x3(1.6605, -0.1246, -0.0182, -0.5876, 1.1329, -0.1006, -0.0728, -0.0083, 1.1187);
static const float3x3 kSrgbToRec2020 = float3x3(0.6274, 0.0691, 0.0164, 0.3293, 0.9195, 0.0880, 0.0433, 0.0113, 0.8956);
static const float3x3 kAgxInset = float3x3(0.856627153315983, 0.137318972929847, 0.11189821299995,
                                           0.0951212405381588, 0.761241990602591, 0.0767994186031903,
                                           0.0482516061458583, 0.101439036467562, 0.811302368396859);
static const float3x3 kAgxOutset = float3x3(1.1271005818144368, -0.1413297634984383, -0.14132976349843826,
                                            -0.11060664309660323, 1.157823702216272, -0.11060664309660294,
                                            -0.016493938717834573, -0.016493938717834257, 1.2519364065950405);
static const float kAgxMinEV = -12.47393, kAgxMaxEV = 4.026069;

float3 agxContrast(float3 x) {
  const float3 x2 = x * x, x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

float3 agx(float3 colour, float exposure, float power, float saturation) {
  float3 c = mul(mul(colour * exposure, kSrgbToRec2020), kAgxInset);
  c = clamp((log2(max(c, 1e-10)) - kAgxMinEV) / (kAgxMaxEV - kAgxMinEV), 0.0, 1.0);
  c = agxContrast(c);
  const float luma = dot(c, float3(0.2126, 0.7152, 0.0722));
  c = pow(max(c, 0.0), power);
  c = luma + (c - luma) * saturation;
  c = pow(max(mul(c, kAgxOutset), 0.0), 2.2);
  return clamp(mul(c, kRec2020ToSrgb), 0.0, 1.0);
}
