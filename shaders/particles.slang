// --- Particles' kernels: argsMain, emitMain, simMain (particlecommon.slang has the whole story) ---
#define PARTICLE_KERNELS
#include "particlecommon.slang"

// --- Compute ---

// One thread: the next step's indirect arguments; the init fills the dead list.
[shader("compute")]
[numthreads(64, 1, 1)]
void argsMain(uint3 id : SV_DispatchThreadID) {
  const uint step = uint(params.debug.y);
  const uint N = frame.counts.x;
  const uint cur = frame.counts.w, next = 1u - cur;
  if (step == kStepInit) {
    if (id.x < N) dead[id.x] = N - 1u - id.x;
    if (id.x == 0u) {
      counters[kDead] = N;
      counters[kAlive] = 0u, counters[kAlive + 1u] = 0u;
      counters[kEvents] = 0u, counters[kEvents + 1u] = 0u;
      counters[kDropped] = 0u, counters[kResting] = 0u, counters[kHits] = 0u;
      counters[kDrawArgs] = 0u, counters[kDrawArgs + 1u] = 1u, counters[kDrawArgs + 2u] = 0u, counters[kDrawArgs + 3u] = 0u;
    }
    return;
  }
  if (id.x != 0u) return;
  if (step == kStepEmitArgs) {
    const uint n = frame.counts.y + min(counters[kEvents + cur], frame.counts.z);
    counters[kEmitArgs] = (n + 63u) / 64u, counters[kEmitArgs + 1u] = 1u, counters[kEmitArgs + 2u] = 1u;
    counters[kAlive + next] = 0u;
    counters[kEvents + next] = 0u;
    counters[kResting] = 0u;
    counters[kHits] = 0u;
  } else if (step == kStepSimArgs) {
    counters[kSimArgs] = (counters[kAlive + cur] + 63u) / 64u, counters[kSimArgs + 1u] = 1u, counters[kSimArgs + 2u] = 1u;
  } else {
    counters[kDrawArgs] = 6u * counters[kAlive + next];
    counters[kDrawArgs + 1u] = 1u, counters[kDrawArgs + 2u] = 0u, counters[kDrawArgs + 3u] = 0u;
  }
}

void writeParticle(uint slot, float3 p, float3 v, float life, uint kind, uint seed, float scale, uint tint, float3 normal) {
  const Kind k = kindAt(kind);
  const uint at = slot * kWords;
  pool[at] = asuint(p.x), pool[at + 1u] = asuint(p.y), pool[at + 2u] = asuint(p.z);
  pool[at + 3u] = asuint(v.x), pool[at + 4u] = asuint(v.y), pool[at + 5u] = asuint(v.z);
  pool[at + 6u] = pHalfBits(max(life, 0.02)) << 16;
  pool[at + 7u] = kind | ((seed & 0xFFFFu) << 16);
  if (k.facing == kFree) {
    // A random turn: a unit quaternion from three numbers (Shoemake's).
    const float u1 = hashReal(seed), u2 = hashReal(seed ^ 0x51u) * 2.0 * kPi, u3 = hashReal(seed ^ 0xA7u) * 2.0 * kPi;
    const float4 q = float4(sqrt(1.0 - u1) * sin(u2), sqrt(1.0 - u1) * cos(u2), sqrt(u1) * sin(u3), sqrt(u1) * cos(u3));
    const uint2 b = quatBits(q);
    pool[at + 8u] = b.x, pool[at + 9u] = b.y;
  } else {
    const float angle = hashReal(seed ^ 0x33u) * 2.0 * kPi;
    const float rate = k.spin * (hashReal(seed ^ 0x77u) * 1.5 - 0.75);  // either way, half to three quarters
    pool[at + 8u] = pHalfBits(angle) | (pHalfBits(rate) << 16);
    pool[at + 9u] = normalBits(normal);
  }
  pool[at + 10u] = uint(clamp(scale * 64.0, 1.0, 255.0)) | (tint << 8);
  pool[at + 11u] = 0u;  // lit by its first sim
}

// The CPU's list, then last frame's events: a dead slot each, into this frame's alive list.
[shader("compute")]
[numthreads(64, 1, 1)]
void emitMain(uint3 id : SV_DispatchThreadID) {
  const uint i = id.x;
  const uint cpu = frame.counts.y, cur = frame.counts.w, next = 1u - cur;
  const uint fromEvents = min(counters[kEvents + cur], frame.counts.z);
  if (i >= cpu + fromEvents) return;
  float3 p, v, normal;
  uint kind, seed, tint;
  float life, scale;
  if (i < cpu) {
    const uint at = i * 12u;
    p = float3(asfloat(emits[at]), asfloat(emits[at + 1u]), asfloat(emits[at + 2u]));
    v = float3(asfloat(emits[at + 3u]), asfloat(emits[at + 4u]), asfloat(emits[at + 5u]));
    kind = emits[at + 6u] & 255u;
    const uint material = (emits[at + 6u] >> 8) & 0xFFFFu;
    normal = normalOf(emits[at + 7u]);
    seed = emits[at + 8u];
    life = asfloat(emits[at + 9u]);
    scale = asfloat(emits[at + 10u]);
    const Kind k = kindAt(kind);
    tint = k.tint == kTintMaterial && material != 0xFFFFu ? (materials[material].y & 0xFFFFFFu)
         : k.tint == kTintMaterial ? 0x808080u : rgb8Bits(k.colour);
  } else {
    // An event: 0-2 where, 3-5 its way, 6 the kind | the tint given (bit 8), 7 the tint.
    const uint at = (cur * frame.counts.z + (i - cpu)) * kEventWords;
    p = float3(asfloat(events[at]), asfloat(events[at + 1u]), asfloat(events[at + 2u]));
    v = float3(asfloat(events[at + 3u]), asfloat(events[at + 4u]), asfloat(events[at + 5u]));
    kind = events[at + 6u] & 255u;
    seed = hash(i * 0x9E3779B1u + frame.view.y);
    const Kind k = kindAt(kind);
    // A kind spawned off another takes its colour where it says material.
    tint = k.tint == kTintMaterial && (events[at + 6u] & 256u) != 0u ? events[at + 7u] : rgb8Bits(k.colour);
    life = lerp(k.lifeMin, k.lifeMax, hashReal(seed ^ 0x11u));
    scale = 1.0;
    normal = float3(0.0, 1.0, 0.0);
  }
  if (kind >= frame.view.z) return;
  // A dead slot: none left, it's dropped (counted).
  uint was;
  InterlockedAdd(counters[kDead], 0xFFFFFFFFu, was);
  if (was == 0u || was > frame.counts.x) {
    InterlockedAdd(counters[kDead], 1u);
    InterlockedAdd(counters[kDropped], 1u);
    return;
  }
  const uint slot = dead[was - 1u];
  writeParticle(slot, p, v, life, kind, seed, scale, tint, normal);
  uint a;
  InterlockedAdd(counters[kAlive + cur], 1u, a);
  alive[cur * frame.counts.x + a] = slot;
}

// The curl of three noise potentials: a swirl with no sources or sinks, so dust doesn't pool.
float3 curlAt(float3 p, float t) {
  const float3 q = p * 0.35 + float3(0.0, t * 0.15, 0.0);
  const float e = 1.0 / 32.0;
  const float3 dx = curlNoise.SampleLevel(q + float3(e, 0, 0), 0.0).xyz - curlNoise.SampleLevel(q - float3(e, 0, 0), 0.0).xyz;
  const float3 dy = curlNoise.SampleLevel(q + float3(0, e, 0), 0.0).xyz - curlNoise.SampleLevel(q - float3(0, e, 0), 0.0).xyz;
  const float3 dz = curlNoise.SampleLevel(q + float3(0, 0, e), 0.0).xyz - curlNoise.SampleLevel(q - float3(0, 0, e), 0.0).xyz;
  // A texel's change over its width is about 1: about unit length, times the kind's curl (m/s).
  return float3(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x) * (1.0 / (2.0 * e * 32.0));
}

void spawnEvent(uint next, float3 p, float3 v, int kind, uint count, uint tint) {
  if (kind < 0 || count == 0u) return;
  uint e;
  InterlockedAdd(counters[kEvents + next], count, e);
  for (uint j = 0u; j < count; ++j) {
    if (e + j >= frame.counts.z) return;
    const uint at = (next * frame.counts.z + e + j) * kEventWords;
    events[at] = asuint(p.x), events[at + 1u] = asuint(p.y), events[at + 2u] = asuint(p.z);
    events[at + 3u] = asuint(v.x), events[at + 4u] = asuint(v.y), events[at + 5u] = asuint(v.z);
    events[at + 6u] = uint(kind) | 256u;
    events[at + 7u] = tint;
  }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void simMain(uint3 id : SV_DispatchThreadID) {
  const uint N = frame.counts.x, cur = frame.counts.w, next = 1u - cur;
  if (id.x >= counters[kAlive + cur]) return;
  const uint slot = alive[cur * N + id.x];
  const uint at = slot * kWords;
  float3 p = float3(asfloat(pool[at]), asfloat(pool[at + 1u]), asfloat(pool[at + 2u]));
  float3 v = float3(asfloat(pool[at + 3u]), asfloat(pool[at + 4u]), asfloat(pool[at + 5u]));
  const uint w6 = pool[at + 6u], w7 = pool[at + 7u];
  const float life = pHalf(w6 >> 16);
  const uint kind = w7 & 255u;
  uint flags = (w7 >> 8) & 255u;
  const uint seed = w7 >> 16;
  const Kind k = kindAt(kind);
  const float dt = frame.right.w;
  const float age = float(w6 & 0xFFFFu) / 65535.0 + dt / life;
  const uint tint = pool[at + 10u] >> 8;
  if (age >= 1.0) {
    spawnEvent(next, p, float3(0.0, 0.5, 0.0), k.onDeath, 1u, tint);
    uint d;
    InterlockedAdd(counters[kDead], 1u, d);
    dead[d] = slot;
    return;
  }
  bool died = false;
  // Started inside a solid (a foot's dust at its sole): out over its top.
  if ((flags & kRest) == 0u && k.collide != kNone && solidAt(p)) p.y = cellTop(p.y) + 0.002;
  if ((flags & kRest) != 0u) {
    // Resting: nothing moves it, but it falls again when what's under it goes.
    if (!solidAt(p - float3(0.0, 0.01, 0.0))) flags &= ~kRest;
  } else {
    const float3 air = frame.wind.xyz * k.wind + (k.curl > 0.0 ? curlAt(p, frame.up.w) * k.curl : float3(0.0, 0.0, 0.0));
    v += (air - v) * (1.0 - exp(-k.drag * dt));
    v.y += k.gravity * 9.81 * dt;
    const float3 move = v * dt;
    const float cell = frame.gridMin.w;
    const uint steps = clamp(uint(ceil(max(max(abs(move.x), abs(move.y)), abs(move.z)) / (0.5 * cell))), 1u, 4u);
    float3 step = move / float(steps);
    for (uint s = 0u; s < steps && !died && (flags & kRest) == 0u; ++s) {
      const float3 to = p + step;
      if (k.collide == kNone || !solidAt(to)) {
        p = to;
        continue;
      }
      // The axis it crossed into the solid by: the first whose move alone goes in.
      int axis = 1;
      if (abs(step.y) > 0.0 && solidAt(p + float3(0.0, step.y, 0.0))) axis = 1;
      else if (abs(step.x) > 0.0 && solidAt(p + float3(step.x, 0.0, 0.0))) axis = 0;
      else if (abs(step.z) > 0.0 && solidAt(p + float3(0.0, 0.0, step.z))) axis = 2;
      float3 n = float3(0.0, 0.0, 0.0);
      n[axis] = step[axis] > 0.0 ? -1.0 : 1.0;
      InterlockedAdd(counters[kHits], 1u);
      if (k.collide == kDie) {
        spawnEvent(next, p, reflect(v, n) * 0.3, k.onHit, k.onHitCount, tint);
        died = true;
        break;
      }
      if (k.collide == kSettle && axis == 1 && step.y < 0.0) {
        p.y = cellTop(to.y) + 0.002;
        v = float3(0.0, 0.0, 0.0);
        flags |= kRest | kLanded;
        pool[at + 9u] = normalBits(float3(0.0, 1.0, 0.0));
        break;
      }
      const float speed = length(v);
      if (k.collide == kBounce) {
        v[axis] = -v[axis] * k.bounce;
        if (speed > 0.8) spawnEvent(next, p, reflect(v, n) * 0.2 + n * 0.4, k.onHit, k.onHitCount, tint);
      } else {
        v[axis] = 0.0;
      }
      // Friction along the surface, a hit's share.
      float3 along = v;
      along[axis] = 0.0;
      v -= along * k.friction * 0.5;
      step[axis] = 0.0;
      p += step;
      if (axis == 1 && n.y > 0.0 && length(v) < 0.25) {
        v = float3(0.0, 0.0, 0.0);
        flags |= kRest | kLanded;
        if (k.facing != kFree) pool[at + 9u] = normalBits(n);
      }
    }
  }
  if (died) {
    uint d;
    InterlockedAdd(counters[kDead], 1u, d);
    dead[d] = slot;
    return;
  }
  // The spin, or the tumble, while it moves.
  if ((flags & kRest) == 0u) {
    if (k.facing == kFree) {
      float4 q = quatOf(pool[at + 8u], pool[at + 9u]);
      const float3 axisW = normalize(float3(hashReal(seed) - 0.5, hashReal(seed ^ 0x2Bu) - 0.5, hashReal(seed ^ 0x5Cu) - 0.5) + 1e-4);
      const float3 w = axisW * k.tumble * (0.5 + 0.5 * hashReal(seed ^ 0x99u)) * dt;
      q = normalize(q + 0.5 * float4(w.x * q.w + w.y * q.z - w.z * q.y, -w.x * q.z + w.y * q.w + w.z * q.x,
                                     w.x * q.y - w.y * q.x + w.z * q.w, -w.x * q.x - w.y * q.y - w.z * q.z));
      const uint2 b = quatBits(q);
      pool[at + 8u] = b.x, pool[at + 9u] = b.y;
    } else if (k.spin > 0.0) {
      const uint w8 = pool[at + 8u];
      const float rate = pHalf(w8 >> 16);
      float angle = pHalf(w8 & 0xFFFFu) + rate * dt;
      angle -= floor(angle / (2.0 * kPi)) * 2.0 * kPi;
      pool[at + 8u] = pHalfBits(angle) | (w8 & 0xFFFF0000u);
    }
  } else {
    InterlockedAdd(counters[kResting], 1u);
  }
  // Its light: small cards a particle at a time, in turn (bigger ones per pixel).
  const uint turn = (flags & kRest) != 0u ? 16u : 4u;
  if (float(k.side) <= kSmallCard && (pool[at + 11u] == 0u || (frame.view.y + slot) % turn == 0u)) {
    const float3 toward = -normalize(frame.forward.xyz);
    pool[at + 11u] = rgb9e5(particleLight(p + float3(0.0, 0.02, 0.0), toward));
  }
  pool[at] = asuint(p.x), pool[at + 1u] = asuint(p.y), pool[at + 2u] = asuint(p.z);
  pool[at + 3u] = asuint(v.x), pool[at + 4u] = asuint(v.y), pool[at + 5u] = asuint(v.z);
  pool[at + 6u] = (w6 & 0xFFFF0000u) | uint(saturate(age) * 65535.0);
  pool[at + 7u] = (w7 & 0xFFFF00FFu) | (flags << 8);
  uint a;
  InterlockedAdd(counters[kAlive + next], 1u, a);
  alive[next * N + a] = slot;
}

