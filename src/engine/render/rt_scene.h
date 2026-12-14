#pragma once

// --- Tier A's scene: the field as triangles for the RT cores (plan §2.3, B5) ---
//
// Made from the field (render/field.h), not the terrain mesh, so a ray
// query's hit is the voxel and face Tier B's march finds and everything read
// after a hit (its surface, albedo, texel, GI's entry) is the same.
//
// A tile group's (kFieldGroup x kFieldGroup tile columns, the field's height)
// rectangles, in the field's local voxels: each solid voxel's faces that meet
// a voxel that isn't (or the region's edge), merged per tile per plane into
// rectangles; geometry 2 axis + 0 where the face looks along +axis (the
// voxel's high side), + 1 along -axis. Then the faces where one kind of
// Grid cell meets another (none, leaves, glass), unmerged: geometry 6 + axis,
// the see-through ones. On the GPU a group is a BLAS of those 9 geometries
// (0-5 opaque, 6-8 not), each rectangle two triangles (rtQuadCorners' order).
//
// The ray query (shaders/fieldcommon.slang fieldRtQuery, line for line with
// marchFieldRt): the nearest opaque face along the ray, and the see-through
// faces before it, kept (the nearest kRtSeeThroughMost; past them the ray is
// queried again from the last taken) and taken in order as the march takes leaves and glass
// (field.h marchSeeThrough). The hit is the march's: the voxel behind the
// face (in its plane, the voxel the point is in, nudged into the rectangle),
// its axis, its t; a face met from behind means the ray started in a solid
// voxel (the march's axis -1, t 0).
#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "engine/render/field.h"
#include "engine/vec.h"

namespace bxbe {

inline constexpr int kRtGeometries = 9;
inline constexpr int kRtSeeThrough = 6;  // the first see-through geometry: 6 + axis
inline constexpr int kRtSeeThroughMost = 8;

struct RtRect {
  uint8_t geometry = 0;  // 0-5: 2 axis + (the face looks along -axis); kRtSeeThrough + axis
  uint8_t axis = 0;      // the plane's normal axis
  int32_t k = 0;         // the plane: axis = k (local voxels)
  // Its extent along the other two axes, u = (axis + 1) % 3, v = (axis + 2) % 3: [u0, u1) x [v0, v1).
  int32_t u0 = 0, v0 = 0, u1 = 0, v1 = 0;
};

// Group (gx, gz)'s rectangles (Field::groupsX/Z).
std::vector<RtRect> rtGroupRects(const Field& f, int gx, int gz);
// Every group's, x fastest (on threads).
std::vector<std::vector<RtRect>> rtFieldRects(const Field& f);
// The groups whose rectangles tiles lo..hi (local, inclusive) may change:
// theirs and their neighbours' across a side (a face is its solid voxel's).
std::vector<int> rtGroupsOf(const Field& f, const std::array<int, 3>& lo, const std::array<int, 3>& hi);

// The field's scene as it changes, the field pass to the RT pass: whole,
// every group's (groupsX x groupsZ; 0 x 0 none), else the groups listed.
struct RtChange {
  bool whole = false;
  int groupsX = 0, groupsZ = 0;
  std::vector<std::pair<int, std::vector<RtRect>>> groups;
  bool empty() const { return !whole && groups.empty(); }
};

// A rectangle's four corners (local voxels), (u0, v0), (u1, v0), (u1, v1),
// (u0, v1); its triangles are corners 0 1 2 and 0 2 3.
std::array<Vec3, 4> rtQuadCorners(const RtRect& r);

// The ray query on the CPU: the nearest opaque rectangle along o + t d,
// 0 <= t <= maxT (geometry -1: none), and the see-through ones before it
// (t, axis), in order.
struct RtQuery {
  int geometry = -1;
  double t = 0;
  const RtRect* rect = nullptr;
  std::vector<std::pair<double, int>> seen;
};
RtQuery rtQuery(std::span<const std::vector<RtRect>> groups, const Vec3& o, const Vec3& d, double maxT);

// marchField through the scene: the ray query, the march where it meets
// leaves or glass (the shader's FIELD_RT path, for a ray without a cone).
FieldHit marchFieldRt(const Field& f, std::span<const std::vector<RtRect>> groups, const Vec3& o, const Vec3& d,
                      double maxT, bool glassStops = false, double caustics = 0);

}  // namespace bxbe
