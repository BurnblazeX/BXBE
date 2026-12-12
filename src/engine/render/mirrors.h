#pragma once

// --- Mirror light: the reflective faces as a few flat rectangles (WebBXB core/mirrors.js) ---
//
// The light a polished surface throws onto others (the sun off an iron
// floor, landing on the wall beside it) is gathered, not traced forward: a
// flat mirror of normal N sends the sun one way, so a receiving texel looks
// along the sun mirrored in its plane, D = reflect(L, N), and asks whether
// that ray lands on the mirror; a light at P is seen at its image, P flipped
// across the plane. That needs the mirrors as analytic planes, which this
// builds: every opaque face of the terrain mesh whose art reflects (a _s
// texel smoother than kMirrorSmoothStart; a texel's share of the mirror light
// ramps from there to kMirrorSmoothFull, mirrorcommon.slang), on the Grid, merged greedily
// by plane into rectangles (a 5 x 5 iron floor is one). Slopes' ramps throw
// none (they still show in the view's reflection rays).
//
// Each frame the rectangles near the focus that can reflect anything
// (facing the sun, or a mirrored light within its reach on their side) are
// packed for the shaders (shaders/mirrorcommon.slang): texelgi.slang
// mirrorCacheMain works out each mirror texel's own terms (its Fresnel and
// smoothness, the lobe it sends, its sun and lights' shadows) once, and
// mirrorcommon.slang mirrorLightAt gathers them at the texel cache's texels
// (texellamp.slang) and the rigs' (rig.slang lightMain), marching only the
// receiver-to-mirror leg. CPU and pure, so it is tested headlessly.
#include <array>
#include <cstdint>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "engine/vec.h"

namespace bxbe {

struct TerrainArt;
struct TerrainMesh;

inline constexpr int kMaxMirrors = 32;      // rectangles packed a frame, nearest first
inline constexpr int kMirrorPicked = 4;     // lights mirrored a frame (those throwing most off the mirrors near the focus) ...
inline constexpr int kMirrorLights = 6;     // ... in lanes, two spare: a light leaving fades out in its lane as one joining fades in
inline constexpr double kMirrorFade = 0.25;  // seconds to fade a lane's light in or out (WebBXB's SHADOW_FADE_SECONDS)
inline constexpr uint32_t kMirrorWords = 2 * (1 + kMirrorLights);  // a mirror texel's cache words: the sun's two, each lane's two
inline constexpr uint32_t kMirrorTexels = 1u << 18;               // the cache's mirror texels (packing stops short of it)
inline constexpr uint32_t kMirrorHeader = 5;                       // float4s before the rectangles
inline constexpr uint32_t kMirrorRectFloat4s = 4;
inline constexpr uint32_t kMirrorSunBit = 1u << kMirrorLights;     // in a rectangle's mask, after the lights' bits
inline constexpr double kMirrorReach = 24.0;  // metres: how far reflected sun is gathered
inline constexpr int kMirrorSmoothStart = 128;  // _s red (smoothness x 255): past it a texel throws mirror light ...
inline constexpr int kMirrorSmoothFull = 192;   // ... all of its Fresnel from here

// The two in-plane axes for a face along axis (0 x, 1 y, 2 z), in order.
inline constexpr int kMirrorPlaneAxes[3][2] = {{1, 2}, {0, 2}, {0, 1}};

// A face of the mesh that reflects, on the Grid: its plane in 36ths of a
// block (world: (block + 0.5) x 36), its extent in world Grid cells
// (block x Grid + cell), half-open.
struct MirrorQuad {
  int axis = 1, sign = 1;
  int plane36 = 0;
  int u0 = 0, u1 = 0, v0 = 0, v1 = 0;
};

// A mirror rectangle, metres: its normal is sign along axis, it lies at
// plane along it, and spans min .. max along kMirrorPlaneAxes[axis].
struct MirrorRect {
  int axis = 1, sign = 1;
  double plane = 0;
  std::array<double, 2> min{}, max{};
};

// By art layer: 1 where any of its _s texels is smoother than kMirrorSmoothStart.
std::vector<uint8_t> reflectiveLayers(const TerrainArt& art);
// The mesh's opaque and cut-out axis-aligned quads whose layer reflects, appended to out;
// glass: its translucent faces' too (glass_glare: glass glares at its own F0, as WebBXB's).
void mirrorQuads(const TerrainMesh& mesh, const std::vector<uint8_t>& reflective, std::vector<MirrorQuad>& out,
                 bool glass = false);
// The quads, coplanar ones merged greedily (by rows of Grid cells) into rectangles.
std::vector<MirrorRect> mergeMirrors(std::span<const MirrorQuad> quads);

// A light that may be mirrored: where its flame is, its flame's radius and
// reach (metres), its brightness (luminance), its row in Tier B's light list
// (-1: an empty lane), its lane's weight (fading in or out).
struct MirrorLight {
  Vec3 at;
  double radius = 0.1, reach = 1, brightness = 1;
  int index = -1;
  double weight = 1;
};
// The budget's best (indices into lights): by what each would throw off the
// rectangles near the focus (its falloff at the rectangle nearest it, times
// how near the focus that rectangle is).
std::vector<int> pickMirrored(std::span<const MirrorLight> lights, std::span<const MirrorRect> rects, const Vec3& focus,
                              int budget);

// The mirrored lights' lanes (WebBXB lights.js mirrorWeight): a lane holds a
// light (its key) and its weight. Each frame those picked ease toward 1 and
// the rest toward 0 by step (the frame's seconds / kMirrorFade), linearly; a
// picked light not in a lane takes a free one (none free: it waits), at 1 at
// once if it's new (not in known: just lit, or the first frame), else from 0;
// a lane is freed at 0, or at once when its light is gone (not in present: put out).
struct MirrorLane {
  std::string key;
  double weight = 0;
};
void easeMirrorLanes(std::array<MirrorLane, kMirrorLights>& lanes, std::span<const std::string> picked,
                     const std::set<std::string>& present, const std::set<std::string>& known, double step);

// What a rectangle can reflect this frame: bit j, mirrored light j reaches it
// from its side; kMirrorSunBit, it faces the sun (sunOn). box: round every
// receiver its reflected sun reaches (the rectangle swept kMirrorReach along
// it). receivers: round every receiver anything it reflects reaches (the sun's
// box and each mirrored light's image's reach). mirrored: by lane (index -1 an empty one).
struct MirrorReach {
  uint32_t mask = 0;
  std::array<double, 6> box{};  // min xyz, max xyz
  std::array<double, 6> receivers{};
};
MirrorReach mirrorReach(const MirrorRect& r, const Vec3& sun, bool sunOn, std::span<const MirrorLight> mirrored);

// A rectangle's mirror texels along u and v (kModelTexelMetres each).
std::array<uint32_t, 2> mirrorTexelDims(const MirrorRect& r);

// The frame's list (mirrorcommon.slang): the nearest kMaxMirrors to focus
// that reflect anything, meet area (min xyz, max xyz: the field's window)
// and can light something in view (their receivers' box inside each of
// planes, a . (x, y, z) + d >= 0: the view's sides), while their texels fit
// capacity: a mirror whose light lands out of view costs the frame nothing. out: kMirrorHeader +
// kMaxMirrors x kMirrorRectFloat4s float4s, filled:
//   [0] (rectangles, mirror texels, 0, 0)  [1], [2] each lane's light's row in the light list, -1 none
//   [3], [4] each lane's weight
//   per rectangle: (axis, sign, plane, mask), (umin, vmin, umax, vmax),
//   (sun box min xyz, its first texel), (sun box max xyz, its texels along u).
struct MirrorPack {
  uint32_t count = 0, texels = 0;
};
MirrorPack packMirrors(std::span<const MirrorRect> rects, const Vec3& focus, const Vec3& sun, bool sunOn,
                       std::span<const MirrorLight> mirrored, const std::array<double, 6>& area, uint32_t capacity,
                       std::vector<float>& out, std::span<const std::array<double, 4>> planes = {});
// The view's four sides from a view-projection (clip = M (x, y, z, 1)), as packMirrors takes them.
std::array<std::array<double, 4>, 4> viewSides(const std::array<std::array<float, 4>, 4>& m);

}  // namespace bxbe
