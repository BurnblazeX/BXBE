#include "engine/render/camera.h"

#include <algorithm>
#include <cmath>

namespace bxbe {

void CameraRig::update(double dt, const CameraKeys& keys, const Vec3* focus) {
  // The ease was tuned per frame at 60 Hz; this is the same fraction for any dt.
  const double ease = 1 - std::pow(1 - kCameraEase, dt * 60);
  if (focus) pivot = pivot + (*focus - pivot) * ease;  // following: WebBXB's pivot.lerp(focus, ease)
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
  const CameraFraming& f = framing(mode);
  fov += ((fovOverride > 0 ? fovOverride : f.fovDegrees) - fov) * ease;
  pitch += (f.pitch - pitch) * ease;
  heading += (settledHeading() - heading) * ease;
  distance += (f.distance - distance) * ease;
}

void CameraRig::settle() {
  const CameraFraming& f = framing(mode);
  fov = fovOverride > 0 ? fovOverride : f.fovDegrees;
  pitch = f.pitch;
  heading = settledHeading();
  distance = f.distance;
}

Vec3 CameraRig::eye() const {
  const double xz = distance * std::cos(pitch);
  return {pivot.x + xz * std::sin(heading), pivot.y + distance * std::sin(pitch), pivot.z + xz * std::cos(heading)};
}

Vec3 CameraRig::rayThrough(double sx, double sy, double aspect) const {
  // lookAt's basis: forward, right (s) and up (u).
  const Vec3 f = (pivot - eye()).normalized();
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
