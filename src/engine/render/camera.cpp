#include "engine/render/camera.h"

#include <algorithm>
#include <cmath>

namespace bxbe {

void CameraRig::update(double dt, const CameraKeys& keys, const Vec3* focus) {
  // The ease was tuned per frame at 60 Hz; this is the same fraction for any dt.
  const double ease = 1 - std::pow(1 - kCameraEase, dt * 60);
  // Following: WebBXB's pivot.lerp(focus, ease), quicker as it zooms in, so
  // the player's lag behind the middle is the same share of the picture at
  // any zoom (22 m off it lags 1.3 m at a sprint; 5 m off, 0.3 m).
  if (focus) {
    const double quicker = std::max(1.0, kExploreFraming.distance / std::max(distance, 0.1));
    const double follow = 1 - std::pow(1 - kCameraEase, dt * 60 * quicker);
    pivot = pivot + (*focus - pivot) * follow;
  }
  // Free cam: WASD moves the pivot, screen-relative.
  double rx = 0, rz = 0;
  if (keys.w) rz -= 1;
  if (keys.s) rz += 1;
  if (keys.a) rx -= 1;
  if (keys.d) rx += 1;
  if (rx != 0 || rz != 0) {
    const double len = std::hypot(rx, rz), h = settledHeading();
    const double c = std::cos(h), s = std::sin(h), step = kFreeCamSpeed * dt / len;
    pivot.x += (rx * c + rz * s) * step;
    pivot.z += (-rx * s + rz * c) * step;
  }
  const Target t = target();
  fov += (t.fov - fov) * ease;
  pitch += (t.pitch - pitch) * ease;
  heading += (settledHeading() - heading) * ease;
  distance += (t.distance - distance) * ease;
  ahead += (t.ahead - ahead) * ease;
  up += (t.up - up) * ease;
}

CameraRig::Target CameraRig::target() const {
  const CameraFraming& f = framing(mode);
  Target t{f.fovDegrees, f.distance, f.pitch, 0, 0};
  if (mode == CameraMode::Explore) {
    const double z = std::clamp(zoom, 0.0, 1.0);
    t.fov += (close.fovDegrees - t.fov) * z;
    t.distance *= std::pow(std::max(close.distance, 0.1) / t.distance, z);
    t.pitch += (close.pitchDegrees * std::numbers::pi / 180 - t.pitch) * z;
    t.ahead = close.ahead * z;
    t.up = close.up * z;
  }
  if (fovOverride > 0) t.fov = fovOverride;
  if (pitchOverride > 0) t.pitch = pitchOverride * std::numbers::pi / 180;
  return t;
}

void CameraRig::pinch(double ratio) {
  const double span = std::log(kExploreFraming.distance / std::max(close.distance, 0.1));
  if (ratio > 0 && span > 1e-6) zoom = std::clamp(zoom + std::log(ratio) / span, 0.0, 1.0);
}

void CameraRig::settle() {
  const Target t = target();
  fov = t.fov;
  pitch = t.pitch;
  heading = settledHeading();
  distance = t.distance;
  ahead = t.ahead;
  up = t.up;
}

Vec3 CameraRig::aim() const {
  return {pivot.x - ahead * std::sin(heading), pivot.y + up, pivot.z - ahead * std::cos(heading)};
}

Vec3 CameraRig::eye() const {
  const Vec3 a = aim();
  const double xz = distance * std::cos(pitch);
  return {a.x + xz * std::sin(heading), a.y + distance * std::sin(pitch), a.z + xz * std::cos(heading)};
}

Vec3 CameraRig::rayThrough(double sx, double sy, double aspect) const {
  // lookAt's basis: forward, right (s) and up (u).
  const Vec3 f = (aim() - eye()).normalized();
  const Vec3 s = Vec3{-f.z, 0, f.x}.normalized();
  const Vec3 u{s.y * f.z - s.z * f.y, s.z * f.x - s.x * f.z, s.x * f.y - s.y * f.x};
  const double t = std::tan(fov * std::numbers::pi / 360);
  return (f + s * (sx * t * aspect) + u * (sy * t)).normalized();
}

Mat4 CameraRig::projection(double aspect) const {
  return perspectiveReversedZ(fov * std::numbers::pi / 180, aspect, 0.1);
}

Vec3 FlyCam::forward() const {
  return {-std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch)};
}

Vec3 FlyCam::right() const { return {std::cos(yaw), 0, -std::sin(yaw)}; }

void FlyCam::look(double dYaw, double dPitch) {
  constexpr double kMost = 89 * std::numbers::pi / 180;
  yaw = std::remainder(yaw + dYaw, 2 * std::numbers::pi);
  pitch = std::clamp(pitch + dPitch, -kMost, kMost);
}

void FlyCam::lookFrom(const Vec3& eye, const Vec3& target) {
  position = eye;
  const Vec3 d = (target - eye).normalized();
  yaw = std::atan2(-d.x, -d.z);
  pitch = 0;
  look(0, std::asin(std::clamp(d.y, -1.0, 1.0)));
}

void FlyCam::fly(double dt, int forwardKeys, int rightKeys, int upKeys, bool fast) {
  const Vec3 move = forward() * forwardKeys + right() * rightKeys + Vec3{0, 1, 0} * upKeys;
  const double l = move.length();
  if (l < 1e-9) return;
  position += move * (speed * (fast ? kFlyFast : 1) * dt / l);
}

Mat4 FlyCam::projection(double aspect) const { return perspectiveReversedZ(fov * std::numbers::pi / 180, aspect, 0.05); }

Vec3 FlyCam::rayThrough(double sx, double sy, double aspect) const {
  const Vec3 f = forward(), s = right();
  const Vec3 u{s.y * f.z - s.z * f.y, s.z * f.x - s.x * f.z, s.x * f.y - s.y * f.x};
  const double t = std::tan(fov * std::numbers::pi / 360);
  return (f + s * (sx * t * aspect) + u * (sy * t)).normalized();
}

}  // namespace bxbe
