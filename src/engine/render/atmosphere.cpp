#include "engine/render/atmosphere.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <numbers>

namespace bxbe {

namespace {

constexpr double kPi = std::numbers::pi;
// Earth (Hillaire 2020's, km).
constexpr double kBottom = 6360, kTop = 6460;
const Vec3 kRayleigh{5.802e-3, 13.558e-3, 33.1e-3};
constexpr double kRayleighHeight = 8;
constexpr double kMieScatter = 3.996e-3, kMieAbsorb = 0.444e-3, kMieHeight = 1.2;
const Vec3 kOzone{0.650e-3, 1.881e-3, 0.085e-3};
constexpr double kOzoneCentre = 25, kOzoneHalf = 15;

Vec3 mul(const Vec3& a, const Vec3& b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
Vec3 vexp(const Vec3& a) { return {std::exp(a.x), std::exp(a.y), std::exp(a.z)}; }
double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double luminance(const Vec3& c) { return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z; }
// The light a step adds, integrated over it: (S - S T) / extinction.
Vec3 stepIntegral(const Vec3& s, const Vec3& t, const Vec3& ext) {
  return {s.x * (1 - t.x) / ext.x, s.y * (1 - t.y) / ext.y, s.z * (1 - t.z) / ext.z};
}

double rayleighPhase(double c) { return 3 / (16 * kPi) * (1 + c * c); }
double miePhase(double c, double g) {  // Cornette-Shanks
  const double k = 3 / (8 * kPi) * (1 - g * g) / (2 + g * g);
  return k * (1 + c * c) / std::pow(std::max(1 + g * g - 2 * g * c, 1e-6), 1.5);
}

// The distance along a ray from p to a sphere round the planet's centre: the
// nearest ahead, or -1.
double toSphere(const Vec3& p, const Vec3& d, double radius) {
  const double b = dot(p, d), c = dot(p, p) - radius * radius;
  const double disc = b * b - c;
  if (disc < 0) return -1;
  const double s = std::sqrt(disc);
  if (-b - s >= 0) return -b - s;
  if (-b + s >= 0) return -b + s;
  return -1;
}

// A ray from radius r with cos zenith mu hits the ground.
bool hitsGround(double r, double mu) { return mu < 0 && r * r * (mu * mu - 1) + kBottom * kBottom >= 0; }

// The transmittance LUT's (Bruneton's) mapping.
const double kH = std::sqrt(kTop * kTop - kBottom * kBottom);
void transUv(double r, double mu, double* u, double* v) {
  const double rho = std::sqrt(std::max(r * r - kBottom * kBottom, 0.0));
  const double d = std::max(0.0, -r * mu + std::sqrt(std::max(r * r * (mu * mu - 1) + kTop * kTop, 0.0)));
  const double dMin = kTop - r, dMax = rho + kH;
  *u = (d - dMin) / (dMax - dMin);
  *v = rho / kH;
}
void transFromUv(double u, double v, double* r, double* mu) {
  const double rho = kH * v;
  *r = std::sqrt(rho * rho + kBottom * kBottom);
  const double dMin = kTop - *r, dMax = rho + kH, d = dMin + u * (dMax - dMin);
  *mu = d == 0 ? 1 : std::clamp((kH * kH - rho * rho - d * d) / (2 * *r * d), -1.0, 1.0);
}

Vec3 bilinear(const std::vector<Vec3>& lut, int w, int h, double u, double v) {
  const double fx = std::clamp(u * w - 0.5, 0.0, w - 1.0), fy = std::clamp(v * h - 0.5, 0.0, h - 1.0);
  const int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy);
  const int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
  const double tx = fx - x0, ty = fy - y0;
  const Vec3 a = lut[y0 * w + x0] * (1 - tx) + lut[y0 * w + x1] * tx;
  const Vec3 b = lut[y1 * w + x0] * (1 - tx) + lut[y1 * w + x1] * tx;
  return a * (1 - ty) + b * ty;
}

// SH basis (real, the irradiance's order).
std::array<double, 9> shBasis(const Vec3& n) {
  return {0.282095,
          0.488603 * n.y,
          0.488603 * n.z,
          0.488603 * n.x,
          1.092548 * n.x * n.y,
          1.092548 * n.y * n.z,
          0.315392 * (3 * n.z * n.z - 1),
          1.092548 * n.x * n.z,
          0.546274 * (n.x * n.x - n.y * n.y)};
}

}  // namespace

uint16_t toHalf(float f) {
  const uint32_t x = std::bit_cast<uint32_t>(f);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int e = static_cast<int>((x >> 23) & 0xff) - 127 + 15;
  uint32_t m = x & 0x7fffffu;
  if (((x >> 23) & 0xff) == 0xff) return static_cast<uint16_t>(sign | 0x7c00u | (m ? 0x200u : 0));
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7bffu);  // clamp to the largest
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    m |= 0x800000u;
    const int shift = 14 - e;
    uint32_t h = m >> shift;
    if ((m >> (shift - 1)) & 1u) ++h;  // round
    return static_cast<uint16_t>(sign | h);
  }
  uint32_t h = sign | (static_cast<uint32_t>(e) << 10) | (m >> 13);
  if (m & 0x1000u) ++h;  // round (a carry into the exponent is right)
  return static_cast<uint16_t>(h);
}

float fromHalf(uint16_t h) {
  const uint32_t sign = (h & 0x8000u) << 16;
  const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ffu;
  if (e == 0) return std::bit_cast<float>(sign) + (sign ? -1.0f : 1.0f) * std::ldexp(static_cast<float>(m), -24);
  if (e == 31) return std::bit_cast<float>(sign | 0x7f800000u | (m << 13));
  return std::bit_cast<float>(sign | ((e + 112) << 23) | (m << 13));
}

Atmosphere::Medium Atmosphere::medium(double h) const {
  h = std::max(h, 0.0);
  Medium m;
  m.rayleigh = kRayleigh * (params_.rayleigh * std::exp(-h / kRayleighHeight));
  const double mieDensity = params_.mie * std::exp(-h / kMieHeight);
  const double s = kMieScatter * mieDensity;
  m.mie = {s, s, s};
  const double ozone = params_.ozone * std::max(0.0, 1 - std::abs(h - kOzoneCentre) / kOzoneHalf);
  const double mieExt = (kMieScatter + kMieAbsorb) * mieDensity;
  m.extinction = m.rayleigh + Vec3{mieExt, mieExt, mieExt} + kOzone * ozone;
  // Never quite clear: the steps divide by it.
  m.extinction = {std::max(m.extinction.x, 1e-9), std::max(m.extinction.y, 1e-9), std::max(m.extinction.z, 1e-9)};
  return m;
}

Atmosphere::Atmosphere(const AtmosphereParams& params) : params_(params) {
  // Transmittance to the top of the atmosphere.
  trans_.resize(kTransW * kTransH);
  for (int j = 0; j < kTransH; ++j) {
    for (int i = 0; i < kTransW; ++i) {
      double r, mu;
      transFromUv((i + 0.5) / kTransW, (j + 0.5) / kTransH, &r, &mu);
      const Vec3 p{0, r, 0}, d{std::sqrt(std::max(1 - mu * mu, 0.0)), mu, 0};
      const double tMax = std::max(toSphere(p, d, kTop), 0.0);
      constexpr int kSteps = 40;
      Vec3 depth;
      for (int s = 0; s < kSteps; ++s) {
        const Vec3 q = p + d * ((s + 0.5) / kSteps * tMax);
        depth += medium(q.length() - kBottom).extinction * (tMax / kSteps);
      }
      trans_[j * kTransW + i] = vexp(depth * -1);
    }
  }
  // Multiple scattering, Ψ_ms by height and the sun's zenith (Hillaire §5.5).
  ms_.resize(kMs * kMs);
  constexpr int kDirs = 8, kSteps = 20;
  for (int j = 0; j < kMs; ++j) {
    const double r = kBottom + std::max((j + 0.5) / kMs * (kTop - kBottom), 0.01);
    for (int i = 0; i < kMs; ++i) {
      const double muS = -1 + 2 * (i + 0.5) / kMs;
      const Vec3 p{0, r, 0}, sun{std::sqrt(std::max(1 - muS * muS, 0.0)), muS, 0};
      Vec3 l2, fms;
      for (int a = 0; a < kDirs; ++a) {
        for (int b = 0; b < kDirs; ++b) {
          const double cosT = 1 - 2 * (a + 0.5) / kDirs, sinT = std::sqrt(1 - cosT * cosT);
          const double phi = 2 * kPi * (b + 0.5) / kDirs;
          const Vec3 d{sinT * std::cos(phi), cosT, sinT * std::sin(phi)};
          const double tGround = toSphere(p, d, kBottom), tTop = toSphere(p, d, kTop);
          const bool ground = tGround > 0;
          const double tMax = ground ? tGround : std::max(tTop, 0.0);
          Vec3 t{1, 1, 1}, l, f;
          for (int s = 0; s < kSteps; ++s) {
            const double dt = tMax / kSteps;
            const Vec3 q = p + d * ((s + 0.5) * dt);
            const double rq = q.length();
            const Medium m = medium(rq - kBottom);
            const Vec3 step = vexp(m.extinction * -dt);
            const double mu = dot(q * (1 / rq), sun);
            const Vec3 scatter = m.rayleigh + m.mie;
            const Vec3 sunT = hitsGround(rq, mu) ? Vec3{} : transmittance(rq, mu);
            l += mul(t, stepIntegral(mul(sunT, scatter) * (1 / (4 * kPi)), step, m.extinction));
            f += mul(t, stepIntegral(scatter, step, m.extinction));
            t = mul(t, step);
          }
          if (ground) {
            const Vec3 q = p + d * tGround;
            const double mu = dot(q.normalized(), sun);
            l += mul(t, transmittance(kBottom, mu)) * (std::max(mu, 0.0) * params_.groundAlbedo / kPi);
          }
          // Over the sphere (4π / N) at the isotropic phase (1 / 4π): the mean.
          l2 += l * (1.0 / (kDirs * kDirs));
          fms += f * (1.0 / (kDirs * kDirs));
        }
      }
      // Every order after the second, as a geometric series (Hillaire eq. 9).
      const Vec3 sum{1 / (1 - std::min(fms.x, 0.99)), 1 / (1 - std::min(fms.y, 0.99)), 1 / (1 - std::min(fms.z, 0.99))};
      ms_[j * kMs + i] = mul(l2, sum);
    }
  }
  // The scale: noon's luminance at the ground.
  const double e = 60 * kPi / 180;
  const double noon = luminance(transmittance(Vec3{0, std::sin(e), std::cos(e)}));
  scale_ = noon > 0 ? kNoonSun / noon : 1;
}

Vec3 Atmosphere::transmittance(double r, double mu) const {
  double u, v;
  transUv(r, mu, &u, &v);
  return bilinear(trans_, kTransW, kTransH, u, v);
}

Vec3 Atmosphere::multiple(double r, double muSun) const {
  const double u = (muSun + 1) / 2, v = (r - kBottom) / (kTop - kBottom);
  return bilinear(ms_, kMs, kMs, u, v);
}

Vec3 Atmosphere::transmittance(const Vec3& dir) const {
  const double r = kBottom + kViewerKm;
  const Vec3 d = dir.normalized();
  if (hitsGround(r, d.y)) return {};
  return transmittance(r, d.y);
}

Vec3 Atmosphere::atGround(const Vec3& dir, const Vec3& intensity) const {
  return mul(transmittance(dir), intensity) * scale_;
}

Vec3 Atmosphere::march(const Vec3& dirIn, const SkyLights& lights, int steps) const {
  const Vec3 p{0, kBottom + kViewerKm, 0};
  Vec3 d = dirIn.normalized();
  if (d.y < 1e-3) d = Vec3{d.x, 1e-3, d.z}.normalized();  // the horizon (below it is the zone's void)
  const double tMax = std::max(toSphere(p, d, kTop), 0.0);
  const double cosSun = dot(d, lights.sunDir), cosMoon = dot(d, lights.moonDir);
  const double pr[2] = {rayleighPhase(cosSun), rayleighPhase(cosMoon)};
  const double pm[2] = {miePhase(cosSun, params_.mieG), miePhase(cosMoon, params_.mieG)};
  const Vec3 dirs[2] = {lights.sunDir, lights.moonDir};
  const Vec3 power[2] = {Vec3{1, 1, 1} * scale_, lights.moon * scale_};
  const bool on[2] = {lights.sunDir.y > -0.35, (lights.moon.x + lights.moon.y + lights.moon.z) > 0 && lights.moonDir.y > -0.35};
  Vec3 t{1, 1, 1}, l;
  double t0 = 0;
  for (int s = 0; s < steps; ++s) {
    const double f1 = static_cast<double>(s + 1) / steps;
    const double t1 = tMax * f1 * f1;  // denser near the viewer
    const double dt = t1 - t0, tm = (t0 + t1) / 2;
    t0 = t1;
    const Vec3 q = p + d * tm;
    const double rq = q.length();
    const Vec3 up = q * (1 / rq);
    const Medium m = medium(rq - kBottom);
    const Vec3 step = vexp(m.extinction * -dt);
    Vec3 source;
    for (int k = 0; k < 2; ++k) {
      if (!on[k]) continue;
      const double mu = dot(up, dirs[k]);
      const Vec3 lt = hitsGround(rq, mu) ? Vec3{} : transmittance(rq, mu);
      const Vec3 single = mul(lt, m.rayleigh * pr[k] + m.mie * pm[k]);
      const Vec3 multi = mul(multiple(rq, mu), m.rayleigh + m.mie);
      source += mul(single + multi, power[k]);
    }
    l += mul(t, stepIntegral(source, step, m.extinction));
    t = mul(t, step);
  }
  return l;
}

Vec3 Atmosphere::radiance(const Vec3& dir, const SkyLights& lights) const { return march(dir, lights, 64); }

void Atmosphere::viewUv(const Vec3& dirIn, double sunX, double sunZ, double* u, double* v) {
  const Vec3 d = dirIn.normalized();
  const double zenith = std::acos(std::clamp(d.y, 0.0, 1.0));  // below the horizon reads the horizon
  *v = 1 - std::sqrt(std::max(1 - zenith / (kPi / 2), 0.0));
  const double h = std::hypot(d.x, d.z), sh = std::hypot(sunX, sunZ);
  const double c = (h > 1e-9 && sh > 1e-9) ? std::clamp((d.x * sunX + d.z * sunZ) / (h * sh), -1.0, 1.0) : 1;
  *u = std::sqrt((1 - c) / 2);
}

Vec3 Atmosphere::sampleView(const std::vector<uint16_t>& view, const Vec3& dir, const Vec3& sunDir) {
  double u, v;
  viewUv(dir, sunDir.x, sunDir.z, &u, &v);
  const double fx = std::clamp(u * kViewW - 0.5, 0.0, kViewW - 1.0), fy = std::clamp(v * kViewH - 0.5, 0.0, kViewH - 1.0);
  const int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy);
  const int x1 = std::min(x0 + 1, kViewW - 1), y1 = std::min(y0 + 1, kViewH - 1);
  const double tx = fx - x0, ty = fy - y0;
  auto at = [&](int x, int y) {
    const uint16_t* p = &view[(y * kViewW + x) * 4];
    return Vec3{fromHalf(p[0]), fromHalf(p[1]), fromHalf(p[2])};
  };
  const Vec3 a = at(x0, y0) * (1 - tx) + at(x1, y0) * tx, b = at(x0, y1) * (1 - tx) + at(x1, y1) * tx;
  return a * (1 - ty) + b * ty;
}

Vec3 Atmosphere::irradianceAt(const std::array<Vec3, 9>& c, const Vec3& n) {
  const Vec3 e = c[0] + c[1] * n.y + c[2] * n.z + c[3] * n.x + c[4] * (n.x * n.y) + c[5] * (n.y * n.z) +
                 c[6] * (3 * n.z * n.z - 1) + c[7] * (n.x * n.z) + c[8] * (n.x * n.x - n.y * n.y);
  return {std::max(e.x, 0.0), std::max(e.y, 0.0), std::max(e.z, 0.0)};
}

SkyResult Atmosphere::sky(const SkyLights& lights) const {
  const auto start = std::chrono::steady_clock::now();
  SkyResult out;
  out.lights = lights;
  // The view: its rows by zenith (denser at the horizon), columns by the
  // azimuth from the sun's (denser toward it). The moon is opposite the sun,
  // so it shares the sun's plane of symmetry.
  auto view = std::make_shared<std::vector<uint16_t>>(kViewW * kViewH * 4);
  std::vector<Vec3> rad(kViewW * kViewH);
  const double sunAz = std::atan2(lights.sunDir.z, lights.sunDir.x);
  for (int j = 0; j < kViewH; ++j) {
    const double v = (j + 0.5) / kViewH;
    const double zenith = (1 - (1 - v) * (1 - v)) * (kPi / 2);
    for (int i = 0; i < kViewW; ++i) {
      const double u = (i + 0.5) / kViewW;
      const double az = sunAz + 2 * std::asin(std::clamp(u, 0.0, 1.0));
      const Vec3 d{std::sin(zenith) * std::cos(az), std::cos(zenith), std::sin(zenith) * std::sin(az)};
      const Vec3 l = march(d, lights, 24);
      rad[j * kViewW + i] = l;
      uint16_t* p = &(*view)[(j * kViewW + i) * 4];
      p[0] = toHalf(static_cast<float>(l.x));
      p[1] = toHalf(static_cast<float>(l.y));
      p[2] = toHalf(static_cast<float>(l.z));
      p[3] = toHalf(1.0f);
    }
  }
  out.view = view;
  // The ambient: the sky's radiance over the upper hemisphere, the ground's
  // (lit by the lights and the sky, at the ground albedo) over the lower,
  // projected to L2 SH and convolved with the cosine (Ramamoorthi & Hanrahan).
  std::array<Vec3, 9> L{};
  constexpr int kTheta = 32, kPhi = 64;
  Vec3 skyDown;  // the sky's irradiance on the ground
  for (int a = 0; a < kTheta; ++a) {
    const double th0 = a * (kPi / 2) / kTheta, th1 = (a + 1) * (kPi / 2) / kTheta, th = (th0 + th1) / 2;
    const double solid = (std::cos(th0) - std::cos(th1)) * (2 * kPi / kPhi);
    for (int b = 0; b < kPhi; ++b) {
      const double ph = (b + 0.5) * 2 * kPi / kPhi;
      const Vec3 d{std::sin(th) * std::cos(ph), std::cos(th), std::sin(th) * std::sin(ph)};
      const Vec3 l = sampleView(*view, d, lights.sunDir);
      const auto y = shBasis(d);
      for (int k = 0; k < 9; ++k) L[k] += l * (y[k] * solid);
      skyDown += l * (d.y * solid);
    }
  }
  const Vec3 groundLit = skyDown + atGround(lights.sunDir, {1, 1, 1}) * std::max(lights.sunDir.y, 0.0) +
                         atGround(lights.moonDir, lights.moon) * std::max(lights.moonDir.y, 0.0);
  const Vec3 ground = groundLit * (params_.groundAlbedo / kPi);
  out.groundLights = (groundLit - skyDown) * (params_.groundAlbedo / kPi);
  for (int a = 0; a < kTheta; ++a) {
    const double th0 = kPi / 2 + a * (kPi / 2) / kTheta, th1 = kPi / 2 + (a + 1) * (kPi / 2) / kTheta;
    const double th = (th0 + th1) / 2, solid = (std::cos(th0) - std::cos(th1)) * (2 * kPi / kPhi);
    for (int b = 0; b < kPhi; ++b) {
      const double ph = (b + 0.5) * 2 * kPi / kPhi;
      const Vec3 d{std::sin(th) * std::cos(ph), std::cos(th), std::sin(th) * std::sin(ph)};
      const auto y = shBasis(d);
      for (int k = 0; k < 9; ++k) L[k] += ground * (y[k] * solid);
    }
  }
  // E(n) = Σ A_l L_lm Y_lm(n), the Y's constants folded in.
  const double A[9] = {kPi, 2 * kPi / 3, 2 * kPi / 3, 2 * kPi / 3, kPi / 4, kPi / 4, kPi / 4, kPi / 4, kPi / 4};
  const double Y[9] = {0.282095, 0.488603, 0.488603, 0.488603, 1.092548, 1.092548, 0.315392, 1.092548, 0.546274};
  for (int k = 0; k < 9; ++k) out.irradiance[k] = L[k] * (A[k] * Y[k]);
  // The aerial's multiple scattering at the ground, per unit scattering.
  const double r = kBottom + kViewerKm;
  out.sunMs = multiple(r, lights.sunDir.y) * scale_;
  out.moonMs = mul(multiple(r, lights.moonDir.y), lights.moon) * scale_;
  out.buildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return out;
}

AerialMedium Atmosphere::aerial(double density) const {
  const Medium m = medium(kViewerKm);
  const double perMetre = density / 1000;
  return {m.extinction * perMetre, m.rayleigh * perMetre, m.mie * perMetre, params_.mieG};
}

}  // namespace bxbe
