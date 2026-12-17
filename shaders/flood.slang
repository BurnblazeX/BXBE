// --- The flood's kernels: Tier C's GI spread cell to cell (render/flood.h has the why; this is its step) ---
//
//   shiftMain   a new grid's light: the old one's where it was, the open sky
//               as much as each cell has over it where it wasn't.
//   injectMain  the bounce put into each cell off the surfaces against it: the
//               sun and the lights as the box light has them there (its bricks,
//               lightread.slang), times their colour. A slice of the grid.
//   stepMain    one half of the cells (red or black) takes its light from the
//               six round it, which are all the other half's: in place.
#include "lightread.slang"
#include "skycommon.slang"

struct Params {
  int4 dims;       // the grid in cells; w the half (stepMain), the slice (injectMain)
  int4 shift;      // cells the grid moved (stepMain: z where its slab starts); w the slices
  float4 origin;   // its low corner, metres; w metres a cell
  float4 sun;      // toward the sun; w its light
  float4 set;      // FloodSettings: retention, spread, backScatter, bounceKeep
  float4 open0;    // the open sky's +x, -x, +y; w light cells along a cell
  float4 open1;    // its -y, +z, -z; w the lights' gain
};
[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(0, 1)]] StructuredBuffer<uint> cells;
[[vk::binding(1, 1)]] [[vk::image_format("rgba16f")]] RWTexture3D<float4> light;
[[vk::binding(2, 1)]] [[vk::image_format("rgba16f")]] RWTexture3D<float4> old;
[[vk::binding(3, 1)]] RWStructuredBuffer<uint> inject;  // rgb, a shared exponent (packRgb)

static const int3 kWays[6] = {int3(1, 0, 0), int3(-1, 0, 0), int3(0, 1, 0), int3(0, -1, 0), int3(0, 0, 1), int3(0, 0, -1)};

uint indexOf(int3 c) { return uint((c.z * params.dims.y + c.y) * params.dims.x + c.x); }
uint word(uint i, uint w) { return cells[kFloodHeader + i * kFloodWords + w]; }
bool inside(int3 c) { return all(c >= 0) && all(c < params.dims.xyz); }
bool isSolid(uint w1) { return (w1 & 0x1000000u) != 0u; }
float byteOf(uint w, int k) { return float((w >> uint(8 * k)) & 255u) / 255.0; }
float bright(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

// 9 bits a channel, a 5 bit exponent they share (2^-15 to 2^16): no half floats, which a phone may lack.
uint packRgb(float3 c) {
  const float top = max(c.x, max(c.y, c.z));
  if (top <= 1e-5) return 0u;
  const int e = clamp(int(floor(log2(top))) + 1, -15, 16);
  const uint3 m = uint3(min(c * exp2(float(9 - e)) + 0.5, float3(511.0, 511.0, 511.0)));
  return m.x | (m.y << 9) | (m.z << 18) | (uint(e + 15) << 27);
}
float3 unpackRgb(uint w) {
  return float3(float(w & 511u), float((w >> 9) & 511u), float((w >> 18) & 511u)) * exp2(float(int(w >> 27) - 15 - 9));
}

// A cell's light: the sky's six ways and the bounce.
struct Cell {
  float s[6];
  float3 bounce;
};
int3 layer(int3 c, int k) { return int3(c.x, c.y, c.z + k * params.dims.z); }
Cell unpackCell(float4 a, float4 b, float4 c) {
  Cell l;
  l.s[0] = a.x;
  l.s[1] = a.y;
  l.s[2] = a.z;
  l.s[3] = b.x;
  l.s[4] = b.y;
  l.s[5] = b.z;
  l.bounce = c.rgb;
  return l;
}
Cell cellAtRaw(int3 c) { return unpackCell(light[layer(c, 0)], light[layer(c, 1)], light[layer(c, 2)]); }
Cell outsideCell(float over) {  // past the sides: the open sky, as much as the cell inside has over it
  return unpackCell(float4(params.open0.xyz * over, 1.0), float4(params.open1.xyz * over, 1.0), float4(0.0, 0.0, 0.0, 1.0));
}
void put(int3 c, Cell l, float air) {
  light[layer(c, 0)] = float4(l.s[0], l.s[1], l.s[2], air);
  light[layer(c, 1)] = float4(l.s[3], l.s[4], l.s[5], air);
  light[layer(c, 2)] = float4(l.bounce, air);
}
// What a cell's sky sends on toward d.
float sent(Cell l, int d) {
  const float all = l.s[0] + l.s[1] + l.s[2] + l.s[3] + l.s[4] + l.s[5];
  const float along = l.s[d], across = all - along - l.s[d ^ 1];
  return params.set.x * ((1.0 - 4.0 * params.set.y) * along + params.set.y * across);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void shiftMain(uint3 id : SV_DispatchThreadID) {
  const int3 c = int3(id);
  if (!inside(c)) return;
  const uint i = indexOf(c);
  inject[i] = 0u;
  const bool wall = isSolid(word(i, 1u));
  Cell l = outsideCell(wall ? 0.0 : byteOf(word(i, 0u), 3));
  const int3 from = c + params.shift.xyz;
  if (!wall && inside(from)) {
    const float4 a = old[layer(from, 0)];
    if (a.w > 0.5) l = unpackCell(a, old[layer(from, 1)], old[layer(from, 2)]);
  }
  put(c, l, wall ? 0.0 : 1.0);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void injectMain(uint3 id : SV_DispatchThreadID) {
  const int3 c = int3(int(id.x), int(id.y), int(id.z) * params.shift.w + params.dims.w);
  if (!inside(c)) return;
  const uint i = indexOf(c);
  const uint w0 = word(i, 0u), w1 = word(i, 1u);
  if ((w1 & 0x80000000u) != 0u) return;  // open all round: nothing to bounce off (shiftMain left it none)
  float3 sum = float3(0.0, 0.0, 0.0);
  if (!isSolid(w1)) {
    const float metres = params.origin.w, lc = metres / params.open0.w;  // a cell, a light cell
    const float3 mid = params.origin.xyz + (float3(c) + 0.5) * metres;
    const uint w2 = word(i, 2u), w3 = word(i, 3u);
    const float3 sun = params.sun.y > 0.0 ? skyLight(params.sun.w) : float3(0.0, 0.0, 0.0);
    for (int d = 0; d < 6; ++d) {
      const int a = d >> 1;
      const int3 n = c + kWays[d];
      const bool in = inside(n);
      if (!in && (d & 1) != 0) continue;
      const uint ni = in ? indexOf(n) : 0u;
      const float shut = 1.0 - ((d & 1) == 0 ? byteOf(w0, a) : byteOf(word(ni, 0u), a));
      if (shut <= 0.002) continue;
      const uint inset = ((d < 4 ? w2 : w3) >> uint(24 + 2 * (d & 3))) & 3u;
      // The light cells before the surface: four filtered reads, each the mean of the ones round it.
      const float sign = (d & 1) == 0 ? 1.0 : -1.0;
      float3 at = mid;
      at[a] += sign * (0.5 * metres - (float(inset) + 0.5) * lc);
      const int u = a == 0 ? 1 : 0, v = a == 2 ? 1 : 2;
      float3 E = float3(0.0, 0.0, 0.0);
      float air = 0.0;
      const float nl = max(-sign * params.sun[a], 0.0);
      for (int k = 0; k < 4; ++k) {
        float3 q = at;
        q[u] += ((k & 1) != 0 ? 0.25 : -0.25) * metres;
        q[v] += ((k & 2) != 0 ? 0.25 : -0.25) * metres;
        const float3 cellQ = cellAt(q);
        float3 t;
        if (!brickAt(cellQ, t)) continue;
        const float4 b = boxLight.SampleLevel(t, 0.0);
        if (b.b < 0.01) continue;
        air += 1.0;
        if (nl > 0.0 && b.r > 0.0) {
          const float3 through = grid.atlasInv.w > 0.5 && b.a > 0.0 ? boxTint.SampleLevel(t, 0.0).rgb : float3(b.r, b.r, b.r);
          E += sun * through * (nl / b.b);
        }
        if (lamps[0].x > 0.5 && lampNear(cellQ)) {
          E += lampLight.SampleLevel(float3(t.xy, t.z * 0.5), 0.0).rgb * (lamps[0].y * params.open1.w / b.b);
        }
      }
      if (air < 0.5) continue;
      float3 albedo = floodRgb(w1);
      if (in && inset == 0u) {
        const float3 theirs = floodRgb(word(ni, 1u));
        if (bright(theirs) > 0.0) albedo = theirs;
      }
      sum += E * albedo * (shut / air);
    }
  }
  inject[i] = packRgb(sum);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void stepMain(uint3 id : SV_DispatchThreadID) {
  int3 c = int3(id) + int3(0, 0, params.shift.z);
  c.x = 2 * c.x + ((c.y + c.z + params.dims.w) & 1);
  if (!inside(c)) return;
  const uint i = indexOf(c);
  const uint w1 = word(i, 1u);
  if (isSolid(w1)) return;  // (shiftMain left it dark)
  const uint w0 = word(i, 0u);
  if ((w1 & 0x80000000u) != 0u) {  // open all round, most of the grid: only its neighbours' light
    const Cell px = cellAtRaw(c + kWays[0]), nx = cellAtRaw(c + kWays[1]), py = cellAtRaw(c + kWays[2]);
    const Cell ny = cellAtRaw(c + kWays[3]), pz = cellAtRaw(c + kWays[4]), nz = cellAtRaw(c + kWays[5]);
    Cell open;
    open.s[0] = sent(nx, 0);
    open.s[1] = sent(px, 1);
    open.s[2] = sent(ny, 2);
    open.s[3] = max(sent(py, 3), byteOf(w0, 3));
    open.s[4] = sent(nz, 4);
    open.s[5] = sent(pz, 5);
    open.bounce = (px.bounce + nx.bounce + py.bounce + ny.bounce + pz.bounce + nz.bounce) * (params.set.w / 6.0) + unpackRgb(inject[i]);
    put(c, open, 1.0);
    return;
  }
  const float over = byteOf(w0, 3), keep = params.set.w / 6.0;
  const float back = params.set.z, across = (1.0 - params.set.z) * 0.25;
  const Cell was = cellAtRaw(c);
  Cell now = outsideCell(0.0);
  const float3 own = floodRgb(w1);
  const float ownBack = float(word(i, 4u) >> 24) / 255.0;
  for (int d = 0; d < 6; ++d) {
    const int a = d >> 1, to = d ^ 1;
    const int3 n = c + kWays[d];
    const bool in = inside(n);
    const uint ni = in ? indexOf(n) : 0u;
    // The face between is the low cell's; past the low sides it's open.
    const bool mine = (d & 1) == 0;
    const float through = mine ? byteOf(w0, a) : in ? byteOf(word(ni, 0u), a) : 1.0;
    if (through > 0.0) {
      const uint g = mine ? word(i, uint(2 + a)) : in ? word(ni, uint(2 + a)) : 0xFFFFFFu;
      const float3 glass = floodRgb(g);
      Cell from;
      if (in) from = cellAtRaw(n);
      else from = outsideCell(over);
      now.s[to] += through * bright(glass) * sent(from, to);
      now.bounce += glass * from.bounce * (through * keep);
    }
    if (through < 1.0) {
      float3 surface = own;
      float k = ownBack;
      if (in) {
        const float3 theirs = floodRgb(word(ni, 1u));
        if (bright(theirs) > 0.0) {
          surface = theirs;
          k = float(word(ni, 4u) >> 24) / 255.0;
        }
      }
      const float off = (1.0 - through) * k * sent(was, d);
      for (int e = 0; e < 6; ++e) now.s[e] += e == to ? off * back : e == d ? 0.0 : off * across;
      now.bounce += surface * was.bounce * ((1.0 - through) * keep);
    }
  }
  now.bounce += unpackRgb(inject[i]);
  now.s[3] = max(now.s[3], over);
  put(c, now, 1.0);
}
