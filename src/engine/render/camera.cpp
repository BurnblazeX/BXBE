#include "engine/render/camera.h"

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
  fov += (f.fovDegrees - fov) * ease;
  pitch += (f.pitch - pitch) * ease;
  heading += (settledHeading() - heading) * ease;
  distance += (f.distance - distance) * ease;
}

void CameraRig::settle() {
  const CameraFraming& f = framing(mode);
  fov = f.fovDegrees;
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

}  // namespace bxbe
