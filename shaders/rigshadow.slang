#pragma once

// --- The rigs' shadows: their cubes as boxes (render/rigs.h appendRigBoxes) ---
//
// A rig's cubes are solid (the skins have no cut-outs on a cube), so each is
// a box turned any way, tested exactly: no cards, no march. The includer
// declares the frame's casters (StructuredBuffer<float4> cards): after the
// sprites' cards, [0].z rigs from float4 [0].w, two each: a sphere round its
// boxes (centre xyz, radius) and (its first box's float4, its boxes); a box
// five float4: three rows taking a world point into the box's frame (axis
// xyz, -axis . centre), (half sides xyz in metres, the cube's mean albedo,
// linear, as r 65536 + g 256 + b), (its faces' first in the frame's rig faces,
// a bit a face drawn (+x -x +y -y +z -z), 1 when it casts nothing: a light's
// cube, which is still seen). A flat cube (a flame's card) isn't a box.
//
//   rigSoft      what they leave of a light along a ray, softened as the cone
//                is (cardshadow.slang sunCards: the ray's least distance to a
//                box over the cone's width there)
//   rigBlocks    whether a segment meets one (Tier C's cells and taps)
//   rigHit       the nearest box a ray meets, its albedo and the face it went
//                in by (GI's rays, reflections: texelgi.slang rigHitLight)
//   rigSkyOcclusion  the share of a face's cosine-weighted sky the boxes
//                cover (Quilez's box occlusion: exact for a box wholly in
//                front of the face, less where it straddles the face's plane)

static const float kRigPi = 3.14159265;

bool anyCasters() { return cards[0].x > 0.5 || cards[0].z > 0.5; }

static const uint kRigBoxStride = 5u;  // float4 a box
bool rigBoxCasts(uint b) { return cards[b + 4u].z < 0.5; }

float3 rigBoxPoint(uint b, float3 p) {
  return float3(dot(cards[b].xyz, p) + cards[b].w, dot(cards[b + 1u].xyz, p) + cards[b + 1u].w,
                dot(cards[b + 2u].xyz, p) + cards[b + 2u].w);
}
float3 rigBoxDir(uint b, float3 d) { return float3(dot(cards[b].xyz, d), dot(cards[b + 1u].xyz, d), dot(cards[b + 2u].xyz, d)); }

// Where a ray o + s d (the box's frame, half sides h) is first in the box for s
// in [0, len]; -1 for a miss. 0 when o is in it.
float rigBoxEnter(float3 o, float3 d, float3 h, float len) {
  const float3 safe = float3(abs(d.x) < 1e-8 ? 1e-8 : d.x, abs(d.y) < 1e-8 ? 1e-8 : d.y, abs(d.z) < 1e-8 ? 1e-8 : d.z);
  const float3 inv = 1.0 / safe;
  const float3 t1 = (-h - o) * inv, t2 = (h - o) * inv;
  const float3 lo = min(t1, t2), hi = max(t1, t2);
  const float enter = max(max(lo.x, lo.y), max(lo.z, 0.0));
  const float leave = min(min(hi.x, hi.y), min(hi.z, len));
  return enter <= leave ? enter : -1.0;
}

// Whether the segment from p along d (a unit) for len passes within m of rig r's sphere.
bool rigNear(uint r, float3 p, float3 d, float len, float m) {
  const uint at = uint(cards[0].w) + 2u * r;
  const float4 s = cards[at];
  const float3 c = p + d * clamp(dot(s.xyz - p, d), 0.0, len);
  return dot(c - s.xyz, c - s.xyz) <= (s.w + m) * (s.w + m);
}

// Whether box b holds the point (as a light's flame in a hand: the hand round
// it doesn't shadow it), grown by m.
bool rigBoxHolds(uint b, float3 q, float m) { return all(abs(rigBoxPoint(b, q)) <= cards[b + 3u].xyz + m); }

// Whether the segment from p along d (a unit) for len meets a box: one holding
// its end (a light's flame) is passed over.
bool rigBlocks(float3 p, float3 d, float len) {
  const uint rigs = uint(cards[0].z);
  for (uint r = 0u; r < rigs; ++r) {
    if (!rigNear(r, p, d, len, 0.0)) continue;
    const float4 g = cards[uint(cards[0].w) + 2u * r + 1u];
    for (uint k = 0u; k < uint(g.y); ++k) {
      const uint b = uint(g.x) + 5u * k;
      if (!rigBoxCasts(b)) continue;
      if (rigBoxEnter(rigBoxPoint(b, p), rigBoxDir(b, d), cards[b + 3u].xyz, len) >= 0.0 && !rigBoxHolds(b, p + d * len, 0.0))
        return true;
    }
  }
  return false;
}

// The face a ray o + s d (the box's frame, half sides h) goes in by at s =
// enter (rigBoxEnter's): +x -x +y -y +z -z; 6 when it starts inside.
uint rigBoxFace(float3 o, float3 d, float3 h, float enter) {
  const float3 x = o + d * enter;
  const float3 off = abs(abs(x) - h) / max(h, 1e-6);  // how far from each pair of faces, in half sides
  if (all(abs(o) < h)) return 6u;
  const uint a = off.x <= off.y && off.x <= off.z ? 0u : (off.y <= off.z ? 1u : 2u);
  return 2u * a + (x[a] > 0.0 ? 0u : 1u);
}

// The nearest box a ray from p along d (a unit) meets within tMax: how far,
// the cube's albedo, its rig, the box (its first float4) and the face it
// went in by (rigBoxFace). false: none.
bool rigHit(float3 p, float3 d, float tMax, out float t, out float3 albedo, out uint rig, out uint box, out uint face) {
  t = tMax;
  albedo = float3(0.0, 0.0, 0.0);
  rig = 0u;
  box = 0u;
  face = 6u;
  bool found = false;
  const uint rigs = uint(cards[0].z);
  for (uint r = 0u; r < rigs; ++r) {
    if (!rigNear(r, p, d, t, 0.0)) continue;
    const float4 g = cards[uint(cards[0].w) + 2u * r + 1u];
    for (uint k = 0u; k < uint(g.y); ++k) {
      const uint b = uint(g.x) + 5u * k;
      const float4 h = cards[b + 3u];
      const float3 o = rigBoxPoint(b, p), dd = rigBoxDir(b, d);
      const float e = rigBoxEnter(o, dd, h.xyz, t);
      if (e < 0.0) continue;  // a miss, or no nearer than the nearest yet (t)
      const uint c = uint(h.w);
      t = e;
      box = b;
      face = rigBoxFace(o, dd, h.xyz, e);
      albedo = float3(float((c >> 16) & 255u), float((c >> 8) & 255u), float(c & 255u)) / 255.0;
      rig = r;
      found = true;
    }
  }
  return found;
}

// Whether any rig could shade a point within r of p from a light along d (a unit, to len; the cone at most cap wide).
bool rigsNear(float3 p, float3 d, float len, float cap, float r) {
  const uint rigs = uint(cards[0].z);
  for (uint k = 0u; k < rigs; ++k) {
    if (rigNear(k, p, d, len, cap + r)) return true;
  }
  return false;
}

// What the boxes leave of a light from p along d (a unit) to len: per box, the
// ray's least distance to it over the cone's width there (perMetre a metre of
// the way, at most cap), 0 where it goes through one; the least of them all.
// A box holding the end (the flame) is passed over.
float rigSoft(float3 p, float3 d, float len, float perMetre, float cap) {
  float vis = 1.0;
  const uint rigs = uint(cards[0].z);
  const float wEnd = max(min(perMetre * len, cap), 1e-4);
  for (uint r = 0u; r < rigs; ++r) {
    if (!rigNear(r, p, d, len, wEnd)) continue;
    const float4 g = cards[uint(cards[0].w) + 2u * r + 1u];
    for (uint k = 0u; k < uint(g.y); ++k) {
      const uint b = uint(g.x) + 5u * k;
      if (!rigBoxCasts(b)) continue;
      const float3 h = cards[b + 3u].xyz;
      const float3 o = rigBoxPoint(b, p), dd = rigBoxDir(b, d);
      // The nearest point's s is within the box's half diagonal of the centre's.
      const float rh = length(h);
      const float sc = -dot(o, dd);
      float a = max(sc - rh, 0.0), z = min(sc + rh, len);
      if (a > z) continue;  // all behind p, or past the end
      const float wMost = max(min(perMetre * z, cap), 1e-4);
      if (length(o + dd * clamp(sc, a, z)) - rh >= wMost) continue;  // never within the cone's width
      if (rigBoxHolds(b, p + d * len, 0.0)) continue;
      if (rigBoxEnter(o, dd, h, len) >= 0.0) return 0.0;
      // The squared distance is convex along the ray: halve on its slope.
      for (int i = 0; i < 10; ++i) {
        const float s = 0.5 * (a + z);
        const float3 x = o + dd * s;
        const float3 e = max(abs(x) - h, 0.0);
        if (dot(e * sign(x), dd) > 0.0) z = s;
        else a = s;
      }
      const float s = 0.5 * (a + z);
      const float dist = length(max(abs(o + dd * s) - h, 0.0));
      vis = min(vis, saturate(dist / max(min(perMetre * s, cap), 1e-4)));
    }
  }
  return vis;
}

// The share of the cosine-weighted hemisphere over n that a box (half sides h)
// covers from o (both in its frame). Signed by the hexagon's turn: negative
// when the box is behind the face, so it clamps to 0.
float rigBoxOcclusion(float3 o, float3 n, float3 h) {
  if (all(abs(o) < h)) return 1.0;
  const float3 sg = float3(o.x >= 0.0 ? 1.0 : -1.0, o.y >= 0.0 ? 1.0 : -1.0, o.z >= 0.0 ? 1.0 : -1.0);
  const float3 f = h * sg;
  const float3 s = float3(h.x - abs(o.x) >= 0.0 ? 1.0 : -1.0, h.y - abs(o.y) >= 0.0 ? 1.0 : -1.0, h.z - abs(o.z) >= 0.0 ? 1.0 : -1.0);
  float3 v[6];
  v[0] = normalize(float3(1.0, 1.0, -1.0) * f - o);
  v[1] = normalize(float3(1.0, s.x, s.x) * f - o);
  v[2] = normalize(float3(1.0, -1.0, 1.0) * f - o);
  v[3] = normalize(float3(s.z, s.z, 1.0) * f - o);
  v[4] = normalize(float3(-1.0, 1.0, 1.0) * f - o);
  v[5] = normalize(float3(s.y, 1.0, s.y) * f - o);
  float sum = 0.0;
  for (int i = 0; i < 6; ++i) {
    const float3 a = v[i], b = v[(i + 1) % 6];
    const float3 c = cross(a, b);
    const float cl = length(c);
    if (cl > 1e-7) sum += dot(n, c / cl) * acos(clamp(dot(a, b), -1.0, 1.0));
  }
  return saturate(sum / (2.0 * kRigPi) * sg.x * sg.y * sg.z);
}

// What the boxes leave of the sky at a face (p on it, n its normal): each
// box's cover, multiplied; boxes farther than kRigAOReach of their largest
// half side are passed over, faded out from three quarters of that.
static const float kRigAOReach = 4.0;
float rigSkyOcclusion(float3 p, float3 n) {
  const float3 q = p + n * 1e-3;  // off the face: the face's own box is behind it, a box on it covers it
  float open = 1.0;
  const uint rigs = uint(cards[0].z);
  for (uint r = 0u; r < rigs; ++r) {
    const uint at = uint(cards[0].w) + 2u * r;
    const float4 s = cards[at];
    const float4 g = cards[at + 1u];
    if (length(q - s.xyz) > s.w * (1.0 + kRigAOReach)) continue;
    for (uint k = 0u; k < uint(g.y); ++k) {
      const uint b = uint(g.x) + 5u * k;
      if (!rigBoxCasts(b)) continue;
      const float3 h = cards[b + 3u].xyz;
      const float3 o = rigBoxPoint(b, q);
      const float reach = kRigAOReach * max(h.x, max(h.y, h.z));
      const float gap = length(max(abs(o) - h, 0.0));
      if (gap >= reach) continue;
      open *= 1.0 - rigBoxOcclusion(o, rigBoxDir(b, n), h) * (1.0 - smoothstep(0.75 * reach, reach, gap));
    }
  }
  return open;
}
