#pragma once

// --- Particles: the kinds, their art and what's emitted (render/world_particles.h runs them) ---
//
// A particle is a small card simulated on the GPU: dust kicked up by a foot,
// an ember, a wood chip. Its KIND (assets/particles/kinds.json) says how it
// moves, looks and ends; this side only lists what to emit each frame (a
// burst: so many at a point, their way and spread; or an emitter: so many a
// second), and the renderer hands the list to the GPU, which owns the
// particles from then on (no readback in play).
//
// kinds.json: {"<kind>": {fields}, ...}, every field optional:
//   sprite     its art: assets/textures/particles/<sprite>.png (default the kind's
//              name), frames left to right, square, at most 64 px; one art pixel
//              is one world texel (6.25 cm at BoxBlade's scale). An optional
//              <sprite>_e.png is its emissive mask (glow). Without the PNG the
//              card is one texel in its tint (the designed fallback: no stand-in art).
//   life       [min, max] seconds
//   fps        its frames a second; or "frames": "life" to play them once over its life
//   facing     upright (default: turned to the camera's heading, leaning back
//              22.5 degrees as the sprites do, spinning in its plane), camera,
//              flat (on the surface it left or landed on), free (tumbling),
//              velocity (along its way across the screen, stretched by speed)
//   gravity    in g (-1 falls as a stone; -0.3 drifts down), drag (1/s, toward
//              the air's own motion), wind (how much the wind carries it), curl
//              (the curl noise's swirl, m/s)
//   collide    none, die, bounce, slide or settle (comes to rest on what it lands
//              on); bounce (the share of speed kept off a hit), friction (0-1)
//   tint       none (its colour, "colour": [r, g, b] 0-1), material (the mean
//              colour of what it came off) or blackbody (white hot to red as it ages)
//   fadeOut    the last share of its life it thins out over (dithered per
//              texel in the world, never blended), glow (emissive strength)
//   spin       radians a second either way (in its plane), tumble (free cards)
//   scale      [min, max], pulse (its size swings this share over its life)
//   onHit, onDeath   a kind spawned where it hits or dies ("onHitCount": how many)
//   priority   which go first when a frame emits more than kMaxEmits
#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/vec.h"
#include "engine/world/materials.h"

namespace bxbe {

enum class ParticleFacing : uint8_t { Upright, Camera, Flat, Free, Velocity };
enum class ParticleCollide : uint8_t { None, Die, Bounce, Slide, Settle };
enum class ParticleTint : uint8_t { None, Material, Blackbody };

struct ParticleKind {
  std::string name, sprite;
  std::array<double, 2> life{1, 1};
  double fps = 0;
  bool framesOverLife = false;
  ParticleFacing facing = ParticleFacing::Upright;
  double gravity = 0, drag = 0, wind = 0, curl = 0;
  ParticleCollide collide = ParticleCollide::None;
  double bounce = 0.3, friction = 0.5;
  ParticleTint tint = ParticleTint::None;
  Vec3 colour{1, 1, 1};  // sRGB 0-1: tint none's
  double fadeOut = 0, glow = 0, spin = 0, tumble = 0, pulse = 0;
  std::array<double, 2> scale{1, 1};
  std::string onHit, onDeath;
  int onHitKind = -1, onDeathKind = -1, onHitCount = 1;
  int priority = 0;
};

struct ParticleKinds {
  std::vector<ParticleKind> list;
  std::vector<std::string> warnings;
  int find(std::string_view name) const;  // -1 for none
};
// The kinds as kinds.json's text holds them; nullopt with what's wrong.
std::optional<ParticleKinds> parseParticleKinds(std::string_view text, std::string* error);
inline constexpr int kMaxParticleKinds = 64;

// The kinds' art, a 64 x 64 layer a frame (top-left side x side of it used).
struct ParticleArt {
  static constexpr int kSide = 64;
  struct Kind {
    int side = 1;         // the frame's pixels a side: 1 without a PNG
    int frames = 1;
    int firstLayer = 0;   // layer 0 is one white texel (no PNG)
    bool glow = false;    // an _e mask was read
  };
  std::vector<Kind> kinds;          // as the kinds' list
  int layers = 1;
  std::vector<uint8_t> rgba;        // layers x 64 x 64 x 4, sRGB
  std::vector<uint8_t> emissive;    // the same, the _e masks (linear; 0 where none)
  std::vector<std::string> problems;
};
ParticleArt loadParticleArt(const std::filesystem::path& dir, const ParticleKinds& kinds);

// So many of a kind at a point: their way (m/s), jittered by `spread` (the
// share of a unit sphere added to the way) and `speedJitter` (the share of the
// speed either way), from within `radius` of `at`.
struct ParticleBurst {
  int kind = -1;
  Vec3 at, velocity;
  double spread = 0.3, speedJitter = 0.3, radius = 0.05;
  int count = 1;
  MaterialId material = kNoMaterial;  // tint material's
  Vec3 normal{0, 1, 0};               // the surface it leaves (flat cards lie on it)
};

// One particle as the GPU's emit list takes it (shaders/particles.slang Emit): 48 bytes.
struct ParticleEmit {
  float pos[3];
  float vel[3];
  uint32_t kindMaterial;  // kind (bits 0-7), material (8-23)
  uint32_t normal;        // snorm8 x 3
  uint32_t seed;
  float life;             // seconds
  float scale;
  uint32_t spare;
};
static_assert(sizeof(ParticleEmit) == 48);

class ParticleSystem {
 public:
  static constexpr size_t kMaxEmits = 1024;  // a frame's

  // The kinds and their art (loadParticleArt; empty: every card a texel).
  void setKinds(ParticleKinds kinds, ParticleArt art = {});
  const ParticleKinds& kinds() const { return kinds_; }
  const ParticleArt& art() const { return art_; }
  uint64_t kindsGeneration() const { return kindsGeneration_; }
  int kind(std::string_view name) const { return kinds_.find(name); }

  void burst(const ParticleBurst& b);
  // A continuous source: `rate` a second of its burst's shape at its place.
  int addEmitter(const ParticleBurst& shape, double rate);
  void setEmitter(int id, const Vec3& at, double rate);
  void removeEmitter(int id);
  void clearEmitters() { emitters_.clear(); }
  size_t emitterCount() const;
  // The emitters' share of this frame (seconds).
  void tick(double dt);

  // This frame's list, emptied: at most kMaxEmits, the lowest priority left
  // out (counted in dropped()).
  std::vector<ParticleEmit> takeEmits();
  uint64_t dropped() const { return dropped_; }
  uint64_t emitted() const { return emitted_; }
  size_t pending() const { return pending_.size(); }
  // Off: bursts are left out at once.
  bool enabled = true;
  void reseed(uint32_t seed) { seed_ = seed, counter_ = 0; }

 private:
  struct Pending {
    ParticleEmit e;
    int priority;
  };
  struct Emitter {
    ParticleBurst shape;
    double rate = 0, owed = 0;
    bool live = false;
  };
  ParticleKinds kinds_;
  ParticleArt art_;
  uint64_t kindsGeneration_ = 0;
  std::vector<Pending> pending_;
  std::vector<Emitter> emitters_;
  uint64_t dropped_ = 0, emitted_ = 0;
  uint32_t seed_ = 0x5eed, counter_ = 0;
};

}  // namespace bxbe
