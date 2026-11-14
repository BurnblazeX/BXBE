#include "engine/sim/rng.h"

#include <cmath>
#include <random>
#include <vector>

namespace bxbe {
namespace {

constexpr double kTwo32 = 4294967296.0;

// splitmix32: a seed's stream for the generator's four words.
struct SplitMix32 {
  uint32_t s;
  uint32_t next() {
    s += 0x9e3779b9u;
    uint32_t z = s;
    z = (z ^ (z >> 16)) * 0x85ebca6bu;
    z = (z ^ (z >> 13)) * 0xc2b2ae35u;
    return z ^ (z >> 16);
  }
};

// UTF-8 to code points, a bad byte read as itself.
template <typename Fn>
void eachCodePoint(std::string_view s, Fn fn) {
  for (size_t i = 0; i < s.size();) {
    const auto c = static_cast<unsigned char>(s[i]);
    int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    if (i + len > s.size()) len = 1;
    uint32_t cp = len == 1 ? c : len == 2 ? c & 0x1F : len == 3 ? c & 0x0F : c & 0x07;
    for (int k = 1; k < len; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    fn(cp);
    i += static_cast<size_t>(len);
  }
}

bool isSpace(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

}  // namespace

uint32_t mix32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  h *= 0x846ca68bu;
  return h ^ (h >> 16);
}

uint32_t hashString(std::string_view utf8) {
  uint32_t h = 0x811c9dc5u;
  auto unit = [&](uint32_t u) {
    h ^= u;
    h *= 0x01000193u;
  };
  eachCodePoint(utf8, [&](uint32_t cp) {
    if (cp >= 0x10000) {
      cp -= 0x10000;
      unit(0xD800 + (cp >> 10));
      unit(0xDC00 + (cp & 0x3FF));
    } else {
      unit(cp);
    }
  });
  return h;
}

uint32_t hash32(std::span<const HashPart> parts) {
  uint32_t h = mix32(0x2545f491u ^ static_cast<uint32_t>(parts.size()));
  for (const HashPart& p : parts) {
    uint32_t word;
    if (const auto* s = std::get_if<std::string_view>(&p.v)) {
      h = mix32(h ^ 0x9e3779b9u);
      word = hashString(*s);
    } else {
      word = static_cast<uint32_t>(std::get<int64_t>(p.v));
    }
    h = mix32(h ^ word);
  }
  return h;
}

uint32_t hash32(std::initializer_list<HashPart> parts) { return hash32(std::span(parts.begin(), parts.size())); }

std::optional<std::string> normaliseSeed(std::string_view text) {
  while (!text.empty() && isSpace(text.front())) text.remove_prefix(1);
  while (!text.empty() && isSpace(text.back())) text.remove_suffix(1);
  if (text.empty()) return std::nullopt;
  // A whole number in a long's range is read as one.
  std::string_view digits = text;
  bool negative = false;
  if (digits.front() == '+' || digits.front() == '-') {
    negative = digits.front() == '-';
    digits.remove_prefix(1);
  }
  const bool number = !digits.empty() && digits.find_first_not_of("0123456789") == std::string_view::npos;
  if (number) {
    while (digits.size() > 1 && digits.front() == '0') digits.remove_prefix(1);
    const std::string_view limit = negative ? "9223372036854775808" : "9223372036854775807";
    const bool fits = digits.size() < limit.size() || (digits.size() == limit.size() && digits <= limit);
    if (fits) return digits == "0" ? std::string("0") : (negative ? "-" : "") + std::string(digits);
  }
  return std::string(text);
}

std::optional<uint32_t> seedKey(std::string_view seed) {
  const auto canonical = normaliseSeed(seed);
  if (!canonical) return std::nullopt;
  return hash32({"world", std::string_view(*canonical)});
}

std::string randomSeed() {
  std::random_device rd;
  const uint64_t w = (uint64_t{rd()} << 32) | rd();
  return std::to_string(static_cast<int64_t>(w));
}

Rng Rng::seeded(uint32_t seed) {
  SplitMix32 next{seed};
  const uint32_t a = next.next(), b = next.next(), c = next.next(), d = next.next();
  Rng rng({a, b, c, d});
  // A few rounds so the first outputs carry no trace of the seeding.
  for (int i = 0; i < 12; ++i) rng.u32();
  return rng;
}

Rng Rng::fromParts(std::initializer_list<HashPart> parts) { return seeded(hash32(parts)); }

uint32_t Rng::u32() {
  auto& [a, b, c, d] = s_;
  const uint32_t t = a + b + d;
  d += 1;
  a = b ^ (b >> 9);
  b = c + (c << 3);
  c = (c << 21) | (c >> 11);
  c += t;
  return t;
}

double Rng::real() { return u32() / kTwo32; }

uint32_t Rng::below(uint64_t n) {
  if (n < 1) n = 1;
  if (n > (uint64_t{1} << 32)) n = uint64_t{1} << 32;
  // Draws past the last whole multiple of n are drawn again.
  const uint64_t limit = (uint64_t{1} << 32) - ((uint64_t{1} << 32) % n);
  uint64_t x = u32();
  while (x >= limit) x = u32();
  return static_cast<uint32_t>(x % n);
}

std::optional<size_t> Rng::weighted(std::span<const double> weights) {
  double total = 0;
  for (double w : weights) total += w;
  double r = real() * total;
  for (size_t i = 0; i < weights.size(); ++i) {
    if (r < weights[i]) return i;
    r -= weights[i];
  }
  // Rounding can leave r a hair past the last weight: the last real item.
  for (size_t i = weights.size(); i-- > 0;) {
    if (weights[i] > 0) return i;
  }
  return std::nullopt;
}

namespace {

double fade(double t) { return t * t * t * (t * (t * 6 - 15) + 10); }
double lattice(uint32_t seed, int32_t ix, int32_t iz) { return hash32({seed, ix, iz}) / kTwo32; }

}  // namespace

double valueNoise2(uint32_t seed, double x, double z) {
  const double fx = std::floor(x), fz = std::floor(z);
  const auto ix = static_cast<int32_t>(fx), iz = static_cast<int32_t>(fz);
  const double u = fade(x - fx), v = fade(z - fz);
  const double a = lattice(seed, ix, iz), b = lattice(seed, ix + 1, iz);
  const double c = lattice(seed, ix, iz + 1), d = lattice(seed, ix + 1, iz + 1);
  const double top = a + (b - a) * u, bottom = c + (d - c) * u;
  return top + (bottom - top) * v;
}

double fbm2(uint32_t seed, double x, double z, int octaves, double lacunarity, double gain) {
  double sum = 0, weight = 1, total = 0, scale = 1;
  for (int o = 0; o < octaves; ++o) {
    sum += valueNoise2(hash32({seed, o}), x * scale, z * scale) * weight;
    total += weight;
    weight *= gain;
    scale *= lacunarity;
  }
  return sum / total;
}

}  // namespace bxbe
