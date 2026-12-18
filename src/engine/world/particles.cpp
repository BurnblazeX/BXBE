// --- Particles: the kinds, their art, the emit list (particles.h has the why) ---
#include "engine/world/particles.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>

#include "engine/json.h"
#include "engine/render/textures.h"  // readPng
#include "engine/sim/rng.h"

namespace bxbe {

int ParticleKinds::find(std::string_view name) const {
  for (size_t i = 0; i < list.size(); ++i) {
    if (list[i].name == name) return static_cast<int>(i);
  }
  return -1;
}

std::optional<ParticleKinds> parseParticleKinds(std::string_view text, std::string* error) {
  const std::optional<JsonValue> json = parseJson(text);
  if (!json || !json->isObject()) {
    if (error) *error = "not a JSON object";
    return std::nullopt;
  }
  ParticleKinds out;
  for (const auto& [name, row] : json->asObject()) {
    if (name.starts_with("_")) continue;
    if (!row.isObject()) {
      if (error) *error = name + ": not an object";
      return std::nullopt;
    }
    if (out.list.size() >= kMaxParticleKinds) {
      out.warnings.push_back(std::format("{}: past {} kinds, left out", name, kMaxParticleKinds));
      continue;
    }
    ParticleKind k;
    k.name = k.sprite = name;
    const auto warn = [&](const std::string& key, std::string_view why) {
      out.warnings.push_back(std::format("{}.{}: {}", name, key, why));
    };
    for (const auto& [key, v] : row.asObject()) {
      const auto number = [&](double& to, double lo, double hi) {
        if (!v.isNumber()) return warn(key, "not a number");
        to = std::clamp(v.asNumber(), lo, hi);
        if (to != v.asNumber()) warn(key, std::format("taken as {}", to));
      };
      const auto range = [&](std::array<double, 2>& to, double lo, double hi) {
        if (v.isNumber()) {
          to[0] = to[1] = std::clamp(v.asNumber(), lo, hi);
        } else if (v.isArray() && v.asArray().size() == 2 && v.asArray()[0].isNumber() && v.asArray()[1].isNumber()) {
          to = {std::clamp(v.asArray()[0].asNumber(), lo, hi), std::clamp(v.asArray()[1].asNumber(), lo, hi)};
          if (to[1] < to[0]) std::swap(to[0], to[1]);
        } else {
          warn(key, "not a number or [min, max]");
        }
      };
      const auto choice = [&](auto& to, std::initializer_list<std::pair<std::string_view, std::remove_reference_t<decltype(to)>>> names) {
        if (v.isString()) {
          for (const auto& [n, value] : names) {
            if (v.asString() == n) return void(to = value);
          }
        }
        warn(key, "not one of its names");
      };
      if (key == "sprite" && v.isString()) k.sprite = v.asString();
      else if (key == "life") range(k.life, 0.02, 600);
      else if (key == "fps") number(k.fps, 0, 60);
      else if (key == "frames") {
        if (v.isString() && v.asString() == "life") k.framesOverLife = true;
        else warn(key, "only \"life\" (play the frames once over its life)");
      } else if (key == "facing") {
        choice(k.facing, {{"upright", ParticleFacing::Upright}, {"camera", ParticleFacing::Camera}, {"flat", ParticleFacing::Flat},
                          {"free", ParticleFacing::Free}, {"velocity", ParticleFacing::Velocity}});
      } else if (key == "gravity") number(k.gravity, -10, 10);
      else if (key == "drag") number(k.drag, 0, 100);
      else if (key == "wind") number(k.wind, 0, 10);
      else if (key == "curl") number(k.curl, 0, 10);
      else if (key == "collide") {
        choice(k.collide, {{"none", ParticleCollide::None}, {"die", ParticleCollide::Die}, {"bounce", ParticleCollide::Bounce},
                           {"slide", ParticleCollide::Slide}, {"settle", ParticleCollide::Settle}});
      } else if (key == "bounce") number(k.bounce, 0, 1);
      else if (key == "friction") number(k.friction, 0, 1);
      else if (key == "tint") {
        choice(k.tint, {{"none", ParticleTint::None}, {"material", ParticleTint::Material}, {"blackbody", ParticleTint::Blackbody}});
      } else if (key == "colour" || key == "color") {
        if (v.isArray() && v.asArray().size() == 3 && std::all_of(v.asArray().begin(), v.asArray().end(), [](const JsonValue& c) { return c.isNumber(); })) {
          const auto& c = v.asArray();
          k.colour = {std::clamp(c[0].asNumber(), 0.0, 1.0), std::clamp(c[1].asNumber(), 0.0, 1.0), std::clamp(c[2].asNumber(), 0.0, 1.0)};
        } else {
          warn(key, "not [r, g, b]");
        }
      } else if (key == "fadeOut") number(k.fadeOut, 0, 1);
      else if (key == "glow") number(k.glow, 0, 100);
      else if (key == "spin") number(k.spin, 0, 100);
      else if (key == "tumble") number(k.tumble, 0, 100);
      else if (key == "pulse") number(k.pulse, 0, 1);
      else if (key == "scale") range(k.scale, 0.05, 4);
      else if (key == "onHit" && v.isString()) k.onHit = v.asString();
      else if (key == "onDeath" && v.isString()) k.onDeath = v.asString();
      else if (key == "onHitCount") {
        double n = 1;
        number(n, 1, 8);
        k.onHitCount = static_cast<int>(n);
      } else if (key == "priority") {
        double n = 0;
        number(n, -100, 100);
        k.priority = static_cast<int>(n);
      } else if (!key.starts_with("_")) {
        warn(key, "isn't a field (left out)");
      }
    }
    out.list.push_back(std::move(k));
  }
  for (ParticleKind& k : out.list) {
    for (auto [name, index] : {std::pair{&k.onHit, &k.onHitKind}, std::pair{&k.onDeath, &k.onDeathKind}}) {
      if (name->empty()) continue;
      *index = out.find(*name);
      if (*index < 0) out.warnings.push_back(std::format("{}: no kind {} to spawn", k.name, *name));
    }
  }
  return out;
}

ParticleArt loadParticleArt(const std::filesystem::path& dir, const ParticleKinds& kinds) {
  ParticleArt art;
  constexpr int S = ParticleArt::kSide;
  constexpr size_t kLayer = static_cast<size_t>(S) * S * 4;
  art.rgba.assign(kLayer, 0);
  art.emissive.assign(kLayer, 0);
  for (int i = 0; i < 4; ++i) art.rgba[i] = 255;  // layer 0's one white texel
  for (const ParticleKind& k : kinds.list) {
    ParticleArt::Kind out;
    std::vector<uint8_t> px;
    int w = 0, h = 0;
    const std::filesystem::path file = dir / (k.sprite + ".png");
    std::error_code ec;
    if (std::filesystem::exists(file, ec)) {
      if (!readPng(file, &px, &w, &h)) {
        art.problems.push_back(k.sprite + ".png: can't be read");
      } else if (h < 1 || h > S || w % h != 0) {
        art.problems.push_back(std::format("{}.png: {} x {}: frames are square, side by side, at most {} px", k.sprite, w, h, S));
      } else {
        out.side = h;
        out.frames = w / h;
        out.firstLayer = art.layers;
        std::vector<uint8_t> glow;
        int gw = 0, gh = 0;
        const std::filesystem::path glowFile = dir / (k.sprite + "_e.png");
        if (std::filesystem::exists(glowFile, ec)) {
          if (readPng(glowFile, &glow, &gw, &gh) && gw == w && gh == h) out.glow = true;
          else art.problems.push_back(k.sprite + "_e.png: not the same size as its art");
        }
        for (int f = 0; f < out.frames; ++f) {
          art.rgba.resize(art.rgba.size() + kLayer, 0);
          art.emissive.resize(art.emissive.size() + kLayer, 0);
          uint8_t* to = art.rgba.data() + static_cast<size_t>(art.layers) * kLayer;
          uint8_t* glowTo = art.emissive.data() + static_cast<size_t>(art.layers) * kLayer;
          for (int y = 0; y < h; ++y) {
            for (int x = 0; x < h; ++x) {
              const size_t from = (static_cast<size_t>(y) * w + static_cast<size_t>(f * h + x)) * 4;
              const size_t at = (static_cast<size_t>(y) * S + x) * 4;
              std::copy_n(&px[from], 4, to + at);
              if (out.glow) std::copy_n(&glow[from], 4, glowTo + at);
            }
          }
          ++art.layers;
        }
      }
    }
    art.kinds.push_back(out);
  }
  return art;
}

// --- The emit list ---

namespace {

uint32_t snorm8(double v) { return static_cast<uint32_t>(static_cast<int>(std::lround(std::clamp(v, -1.0, 1.0) * 127)) & 0xFF); }

}  // namespace

void ParticleSystem::setKinds(ParticleKinds kinds, ParticleArt art) {
  kinds_ = std::move(kinds);
  art_ = std::move(art);
  ++kindsGeneration_;
  pending_.clear();
  for (Emitter& e : emitters_) {
    if (e.shape.kind >= static_cast<int>(kinds_.list.size())) e.live = false;
  }
}

void ParticleSystem::burst(const ParticleBurst& b) {
  if (!enabled || b.kind < 0 || b.kind >= static_cast<int>(kinds_.list.size()) || b.count <= 0) return;
  const ParticleKind& k = kinds_.list[static_cast<size_t>(b.kind)];
  Rng rng = Rng::fromParts({seed_, counter_++});
  const double speed = b.velocity.length();
  const Vec3 n = b.normal.normalized();
  const uint32_t normal = snorm8(n.x) | snorm8(n.y) << 8 | snorm8(n.z) << 16;
  const auto inBall = [&] {  // a point in the unit ball
    for (;;) {
      const Vec3 p{rng.real() * 2 - 1, rng.real() * 2 - 1, rng.real() * 2 - 1};
      if (p.length() <= 1) return p;
    }
  };
  for (int i = 0; i < b.count && pending_.size() < 8 * kMaxEmits; ++i) {
    Vec3 way = speed > 0 ? b.velocity * (1 / speed) : Vec3{};
    way = (way + inBall() * b.spread).normalized();
    const double s = speed * std::max(0.0, 1 + (rng.real() * 2 - 1) * b.speedJitter);
    const Vec3 v = way * s;
    const Vec3 p = b.at + inBall() * b.radius;
    ParticleEmit e{};
    e.pos[0] = static_cast<float>(p.x), e.pos[1] = static_cast<float>(p.y), e.pos[2] = static_cast<float>(p.z);
    e.vel[0] = static_cast<float>(v.x), e.vel[1] = static_cast<float>(v.y), e.vel[2] = static_cast<float>(v.z);
    e.kindMaterial = static_cast<uint32_t>(b.kind) | static_cast<uint32_t>(b.material) << 8;
    e.normal = normal;
    e.seed = rng.u32();
    e.life = static_cast<float>(k.life[0] + (k.life[1] - k.life[0]) * rng.real());
    e.scale = static_cast<float>(k.scale[0] + (k.scale[1] - k.scale[0]) * rng.real());
    pending_.push_back({e, k.priority});
  }
}

int ParticleSystem::addEmitter(const ParticleBurst& shape, double rate) {
  for (size_t i = 0; i < emitters_.size(); ++i) {
    if (!emitters_[i].live) {
      emitters_[i] = {shape, rate, 0, true};
      return static_cast<int>(i);
    }
  }
  emitters_.push_back({shape, rate, 0, true});
  return static_cast<int>(emitters_.size() - 1);
}

void ParticleSystem::setEmitter(int id, const Vec3& at, double rate) {
  if (id < 0 || id >= static_cast<int>(emitters_.size()) || !emitters_[static_cast<size_t>(id)].live) return;
  Emitter& e = emitters_[static_cast<size_t>(id)];
  e.shape.at = at;
  e.rate = rate;
}

void ParticleSystem::removeEmitter(int id) {
  if (id >= 0 && id < static_cast<int>(emitters_.size())) emitters_[static_cast<size_t>(id)].live = false;
}

size_t ParticleSystem::emitterCount() const {
  return static_cast<size_t>(std::count_if(emitters_.begin(), emitters_.end(), [](const Emitter& e) { return e.live; }));
}

void ParticleSystem::tick(double dt) {
  for (Emitter& e : emitters_) {
    if (!e.live || e.rate <= 0) continue;
    e.owed += e.rate * dt;
    const int n = static_cast<int>(e.owed);
    if (n <= 0) continue;
    e.owed -= n;
    ParticleBurst b = e.shape;
    b.count = n;
    burst(b);
  }
}

std::vector<ParticleEmit> ParticleSystem::takeEmits() {
  if (pending_.size() > kMaxEmits) {
    // The highest priority first; within one, the oldest (a burst's whole run stays together).
    std::stable_sort(pending_.begin(), pending_.end(), [](const Pending& a, const Pending& b) { return a.priority > b.priority; });
    dropped_ += pending_.size() - kMaxEmits;
    pending_.resize(kMaxEmits);
  }
  std::vector<ParticleEmit> out;
  out.reserve(pending_.size());
  for (const Pending& p : pending_) out.push_back(p.e);
  emitted_ += out.size();
  pending_.clear();
  return out;
}

}  // namespace bxbe
