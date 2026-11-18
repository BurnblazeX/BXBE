#pragma once

// --- The camera rig (WebBXB render/camera.js) ---
//
// One perspective camera on an orbit round a pivot, eased toward the mode's
// framing: close and steep in explore, following the player; far and narrow
// in battle, near-orthographic, over the arena. Q/E turn it a quarter at a
// time. The pose it has reached - heading, pitch, distance - is what
// everything that faces the camera reads.
//
// Until there's a character, the pivot is flown (free cam): WASD moves it in
// the same screen-relative basis a character walks in.
#include <numbers>

#include "engine/mat.h"
#include "engine/vec.h"

namespace bxbe {

enum class CameraMode { Explore, Battle };

struct CameraFraming {
  double fovDegrees;
  double distance;  // metres from the pivot
  double pitch;     // radians above the horizon
  double headingOffset;
};
inline constexpr CameraFraming kExploreFraming{45, 22, std::numbers::pi / 3.43, 0};
inline constexpr CameraFraming kBattleFraming{8, 125, 0.6154797086703873, std::numbers::pi / 4};  // atan(1/sqrt 2)
inline constexpr double kCameraEase = 0.1;    // of the way a 60 Hz frame
inline constexpr double kFreeCamSpeed = 12;  // m/s

struct CameraKeys {
  bool w = false, a = false, s = false, d = false;
};

class CameraRig {
 public:
  Vec3 pivot;
  int rotationStep = 0;  // quarter turns, from Q/E
  CameraMode mode = CameraMode::Explore;

  // The pose so far, easing toward the mode's.
  double fov = kExploreFraming.fovDegrees;
  double fovOverride = 0;  // `cam fov` (tests: a close look), else 0: the framing's
  double pitch = kExploreFraming.pitch;
  double heading = kExploreFraming.headingOffset;
  double distance = kExploreFraming.distance;

  static const CameraFraming& framing(CameraMode m) { return m == CameraMode::Explore ? kExploreFraming : kBattleFraming; }
  // The heading the mode settles at: the basis a character walks in.
  double settledHeading() const { return rotationStep * std::numbers::pi / 2 + framing(mode).headingOffset; }

  void turn(int quarters) { rotationStep += quarters; }
  // One frame: the pivot eased toward focus (the player) or, without one,
  // flown by keys (free cam); the pose eased toward the mode's.
  void update(double dt, const CameraKeys& keys, const Vec3* focus = nullptr);
  // Straight to the mode's pose, no easing (a zone loaded, a test's screenshot).
  void settle();

  Vec3 eye() const;
  Mat4 view() const { return lookAt(eye(), pivot); }
  Mat4 projection(double aspect) const;
  Mat4 viewProjection(double aspect) const { return projection(aspect) * view(); }
  // The ray from the eye through a point of the picture (sx, sy from -1 to 1,
  // left to right and bottom to top), unit length.
  Vec3 rayThrough(double sx, double sy, double aspect) const;
};

// --- The editor's fly cam ---
//
// Free in place and look: yaw about up (0 looks along -z, as the rig's
// heading), pitch above the horizon (held inside +-89 degrees). It flies in
// its own basis: forward where it looks, right along the ground, up straight up.
inline constexpr double kFlySpeed = 12;      // m/s
inline constexpr double kFlyFast = 4;        // Shift
inline constexpr double kFlyLookPerPixel = 0.0025;  // radians a pixel of mouse

struct FlyCam {
  Vec3 position;
  double yaw = 0, pitch = 0;
  double fov = 60;
  double speed = kFlySpeed;

  Vec3 forward() const;
  Vec3 right() const;
  void look(double dYaw, double dPitch);
  // Looking from eye at target.
  void lookFrom(const Vec3& eye, const Vec3& target);
  // One frame of keys: forward - back, right - left, up - down (each -1..1), fast with Shift.
  void fly(double dt, int forwardKeys, int rightKeys, int upKeys, bool fast);
  Mat4 view() const { return lookAt(position, position + forward()); }
  Mat4 projection(double aspect) const;
  Mat4 viewProjection(double aspect) const { return projection(aspect) * view(); }
  Vec3 rayThrough(double sx, double sy, double aspect) const;
};

}  // namespace bxbe
