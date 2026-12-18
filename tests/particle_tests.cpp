// --- Particles' CPU side (world/particles.h): the kinds file, bursts, emitters, the emit list ---
#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <iterator>

#include "engine/world/particles.h"

using namespace bxbe;

namespace {

ParticleKinds shippedKinds() {
  std::ifstream in(std::filesystem::path(BXBE_SOURCE_DIR) / "assets/particles/kinds.json", std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  std::string error;
  auto k = parseParticleKinds(text, &error);
  INFO(error);
  REQUIRE(k.has_value());
  return *k;
}

}  // namespace

TEST_CASE("the shipped particle kinds read cleanly") {
  const ParticleKinds k = shippedKinds();
  for (const std::string& w : k.warnings) {
    INFO(w);
    CHECK(false);
  }
  const int dust = k.find("dust"), ember = k.find("ember"), chip = k.find("woodChip");
  REQUIRE(dust >= 0);
  REQUIRE(ember >= 0);
  REQUIRE(chip >= 0);
  CHECK(k.list[dust].collide == ParticleCollide::Settle);
  CHECK(k.list[dust].tint == ParticleTint::Material);
  CHECK(k.list[dust].facing == ParticleFacing::Upright);
  CHECK(k.list[ember].tint == ParticleTint::Blackbody);
  CHECK(k.list[ember].framesOverLife);
  CHECK(k.list[chip].facing == ParticleFacing::Free);
  CHECK(k.list[chip].onHitKind == dust);
}

TEST_CASE("a kinds file's mistakes are said, not fatal") {
  std::string error;
  auto k = parseParticleKinds(R"({"a": {"facing": "sideways", "life": [3, 1], "wobble": 2, "onDeath": "nope"}})", &error);
  REQUIRE(k.has_value());
  CHECK(k->list[0].facing == ParticleFacing::Upright);
  CHECK(k->list[0].life[0] == 1);
  CHECK(k->list[0].life[1] == 3);
  CHECK(k->warnings.size() == 3);
  CHECK_FALSE(parseParticleKinds("[]", &error).has_value());
}

TEST_CASE("a burst becomes that many emits, within its life and scale") {
  ParticleSystem ps;
  ps.setKinds(shippedKinds());
  const int dust = ps.kind("dust");
  ParticleBurst b;
  b.kind = dust;
  b.at = {1, 2, 3};
  b.velocity = {0, 1, 0};
  b.count = 20;
  b.material = materialId("grass");
  ps.burst(b);
  const auto list = ps.takeEmits();
  REQUIRE(list.size() == 20);
  for (const ParticleEmit& e : list) {
    CHECK((e.kindMaterial & 0xFF) == static_cast<uint32_t>(dust));
    CHECK((e.kindMaterial >> 8) == materialId("grass"));
    CHECK(e.life >= 0.5f);
    CHECK(e.life <= 0.9f);
    CHECK(e.scale >= 0.9f);
    CHECK(e.scale <= 1.1f);
    CHECK(std::abs(e.pos[0] - 1) <= 0.051f);
    CHECK(e.vel[1] > 0);  // up, jittered
  }
  CHECK(ps.takeEmits().empty());
}

TEST_CASE("past a frame's room the lowest priority goes first, counted") {
  ParticleSystem ps;
  ps.setKinds(shippedKinds());
  ParticleBurst low;
  low.kind = ps.kind("dust");  // priority 0
  low.count = 1000;
  ParticleBurst high;
  high.kind = ps.kind("ember");  // priority 2
  high.count = 100;
  ps.burst(low);
  ps.burst(high);
  const auto list = ps.takeEmits();
  CHECK(list.size() == ParticleSystem::kMaxEmits);
  CHECK(ps.dropped() == 1100 - ParticleSystem::kMaxEmits);
  size_t embers = 0;
  for (const ParticleEmit& e : list) embers += (e.kindMaterial & 0xFF) == static_cast<uint32_t>(high.kind);
  CHECK(embers == 100);
}

TEST_CASE("an emitter gives its rate over time; off, nothing") {
  ParticleSystem ps;
  ps.setKinds(shippedKinds());
  ParticleBurst shape;
  shape.kind = ps.kind("ember");
  const int id = ps.addEmitter(shape, 30);
  for (int i = 0; i < 60; ++i) ps.tick(1.0 / 60);
  CHECK(ps.takeEmits().size() == 30);
  ps.setEmitter(id, {5, 5, 5}, 120);
  ps.tick(0.5);
  const auto list = ps.takeEmits();
  CHECK(list.size() == 60);
  CHECK(std::abs(list[0].pos[0] - 5) < 0.06f);
  ps.removeEmitter(id);
  ps.tick(1);
  CHECK(ps.takeEmits().empty());
  ps.enabled = false;
  ParticleBurst b;
  b.kind = ps.kind("dust");
  b.count = 5;
  ps.burst(b);
  CHECK(ps.takeEmits().empty());
}

TEST_CASE("kinds without art draw a texel; art is read in frames") {
  const ParticleKinds k = shippedKinds();
  const ParticleArt art = loadParticleArt(std::filesystem::path(BXBE_SOURCE_DIR) / "assets/textures/particles_missing", k);
  REQUIRE(art.kinds.size() == k.list.size());
  for (const ParticleArt::Kind& a : art.kinds) {
    CHECK(a.side == 1);
    CHECK(a.frames == 1);
    CHECK(a.firstLayer == 0);
  }
  CHECK(art.layers == 1);
  CHECK(art.rgba[3] == 255);
}
