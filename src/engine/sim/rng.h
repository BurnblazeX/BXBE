#pragma once

// --- Seeded randomness: the same answer on every machine (WebBXB core/rng.js) ---
//
// Everything the world generates from a seed - terrain, which road tile goes
// where, where each tree stands - must come out identical on every machine,
// because co-op clients and a reloaded save rebuild it from the seed rather
// than being sent it. So this keeps to arithmetic that's exact everywhere:
// 32-bit integer maths, and + - * / floor sqrt on doubles, which IEEE 754
// rounds the same on every CPU. Never std::rand, and never sin, cos, exp,
// log or pow in a generator: their last bits are the library's.
//
// Seeds are pure functions of what they're for, never of what ran before:
// chunkSeed(world, cx, cz, layer) gives a chunk the same stream whichever
// order chunks are generated in.
//
// kRngVersion is saved beside the seed. Changing any output here moves every
// generated tree in every save, so it's a version bump. These match WebBXB's
// outputs exactly, so a world made there is the same world here.
#include <array>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>

namespace bxbe {

inline constexpr int kRngVersion = 2;

// --- Hashing ---

// Chris Wellons' lowbias32: every input bit reaches every output bit.
uint32_t mix32(uint32_t h);
// FNV-1a over the text's UTF-16 code units, as JavaScript sees a string.
uint32_t hashString(std::string_view utf8);

// A part of a hash: an integer (taken mod 2^32, so negatives are fine) or text.
struct HashPart {
  std::variant<int64_t, std::string_view> v;
  HashPart(int i) : v(int64_t{i}) {}
  HashPart(int64_t i) : v(i) {}
  HashPart(uint32_t i) : v(int64_t{i}) {}
  HashPart(std::string_view s) : v(s) {}
  HashPart(const char* s) : v(std::string_view(s)) {}
};
// Any number of parts to one uint32. Order matters, and the count: hash32({0})
// isn't hash32({0, 0}). A string takes one more mixing round than a number,
// so "village" and the integer hashString("village") are different parts.
uint32_t hash32(std::initializer_list<HashPart> parts);
uint32_t hash32(std::span<const HashPart> parts);

// A chunk's seed for one generator layer ("terrain", "scatter", ...).
inline uint32_t chunkSeed(uint32_t worldSeed, int cx, int cz, std::string_view layer) {
  return hash32({worldSeed, cx, cz, layer});
}

// --- World seeds, as Minecraft's: text a player can read, type and share ---
//
// A whole number ("-4172", " 007") is read as one, as a 64-bit long: signs
// and leading zeros don't matter, so "007" and "7" are one world. Past 64
// bits it's plain text. Anything else is text as typed but for the spaces
// round it; case counts. Blank means "pick one" (randomSeed).

// The canonical text of a seed, or nullopt for a blank one.
std::optional<std::string> normaliseSeed(std::string_view text);
// The world's key, the uint32 every generator's seeds start from; nullopt for a blank seed.
std::optional<uint32_t> seedKey(std::string_view seed);
// A fresh seed: a signed 64-bit number, as text, from the platform's random source.
std::string randomSeed();

// --- The generator: sfc32, its four words filled from the seed by splitmix32 ---
class Rng {
 public:
  // Resumed exactly where state() left it.
  explicit Rng(std::array<uint32_t, 4> state) : s_(state) {}
  // Seeded by one integer, or by parts hashed as hash32 hashes them.
  static Rng seeded(uint32_t seed);
  static Rng fromParts(std::initializer_list<HashPart> parts);

  uint32_t u32();
  // [0, 1), a multiple of 2^-32: exact in a double, so the same everywhere.
  double real();
  // 0 .. n-1, unbiased; n in 1 .. 2^32.
  uint32_t below(uint64_t n);
  // lo .. hi, both included.
  int64_t range(int64_t lo, int64_t hi) { return lo + below(static_cast<uint64_t>(hi - lo + 1)); }
  bool chance(double p) { return real() < p; }
  template <typename T>
  T& pick(std::span<T> list) {
    return list[below(list.size())];
  }
  // An index, each with the share its weight gives it (0 is never picked);
  // nullopt when every weight is 0.
  std::optional<size_t> weighted(std::span<const double> weights);
  // Fisher-Yates, in place.
  template <typename T>
  void shuffle(std::span<T> list) {
    for (size_t i = list.size(); i-- > 1;) {
      const size_t j = below(i + 1);
      std::swap(list[i], list[j]);
    }
  }
  std::array<uint32_t, 4> state() const { return s_; }

 private:
  std::array<uint32_t, 4> s_;
};

// --- Noise ---
//
// Value noise: a hashed value at every integer lattice point, eased between
// by the quintic fade, a polynomial, so exact everywhere. [0, 1).
double valueNoise2(uint32_t seed, double x, double z);
// Octaves of value noise, each at `lacunarity` times the frequency and `gain`
// times the weight, renormalised to [0, 1); each octave has its own seed.
double fbm2(uint32_t seed, double x, double z, int octaves = 4, double lacunarity = 2, double gain = 0.5);

}  // namespace bxbe
