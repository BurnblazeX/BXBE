// --- The game's particles and material numbers (effects.h has the why) ---
#include "game/effects.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <iterator>

#include "engine/console.h"
#include "engine/cvar.h"
#include "engine/json.h"
#include "engine/log.h"
#include "engine/renderer.h"
#include "engine/render/textures.h"
#include "engine/sim/rng.h"
#include "engine/world/block.h"
#include "engine/world/character.h"
#include "engine/world/gait.h"
#include "engine/world/world.h"

namespace bxbe {
namespace {

std::string fileStamp(const std::filesystem::path& p) {
  std::error_code ec;
  const auto t = std::filesystem::last_write_time(p, ec);
  return ec ? std::string("-") : std::format("{}", t.time_since_epoch().count());
}

std::string readText(const std::filesystem::path& p, bool* ok) {
  std::ifstream in(p, std::ios::binary);
  *ok = static_cast<bool>(in);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::string describe(const MaterialProps& p) {
  return std::format("flammability {}, porosity {}, friction {}, hardness {}, fuel {}, moisture {}, {}{}dust {}{}, burns to {}",
                     p.flammability, p.porosity, p.friction, p.hardness, p.fuel, p.moisture, p.conductive ? "conductive, " : "",
                     p.reflective ? "reflective, " : "", p.dustLevel(), p.dust < 0 ? " (worked out)" : "",
                     p.burnsTo == kNoMaterial ? std::string("nothing (gone)") : materialName(p.burnsTo));
}

}  // namespace

Effects::Effects(const std::filesystem::path& assetsDir, World& world, Renderer& renderer, CvarRegistry& cvars, Console& console)
    : assetsDir_(assetsDir),
      world_(world),
      renderer_(renderer),
      console_(console),
      max_(cvars.addInt("particles_max", 0, 0, 262144,
                        "the particle pool (0: the tier's: C 2048, B 16384 (a phone's 4096), A 65536)")),
      enabled_(cvars.addBool("particles_enabled", true, "particles: emitted, simulated and drawn")),
      view_(cvars.addEnum("particles_view", "off", {"off", "kind", "light", "rest"},
                          "debug view: each particle by its kind's colour, its light alone, or resting (green) / moving (red)",
                          CvarSession)),
      materialView_(cvars.addEnum("material_view", "off", {"off", "flammability", "porosity", "hardness", "dust"},
                                  "debug view: the terrain tinted by a property of its material (blue 0 to red 7)", CvarSession)),
      dustAmount_(cvars.addFloat("dust_amount", 1.0, 0.0, 8.0, "running dust: a gain on what each landing foot kicks up")) {
  loadMaterials();
  loadKinds();
  stamps_ = fileStamps();
  console.addCommand("material", "material [<name>]", "a material's physical numbers (assets/materials.json), or all of them",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() == 2 && a[1] == "reload") {
                         loadMaterials();
                         return out.print("materials.json read again");
                       }
                       if (a.size() == 2) {
                         const MaterialId id = materialId(a[1]);
                         return out.print(std::format("{}: {}", a[1], describe(materialProps(id))));
                       }
                       if (a.size() != 1) return out.fail("usage: material [<name>|reload]");
                       for (size_t id = 0; id < materialCount(); ++id) {
                         const auto m = static_cast<MaterialId>(id);
                         out.print(std::format("  {}: {}", materialName(m), describe(materialProps(m))));
                       }
                       out.print(std::format("{} model materials named", modelMaterialCount()));
                     });
  console.addCommand("particles", "particles [seed <n>|reload]",
                     "the particles: alive, resting, dropped, the grid, the GPU time (counters a few frames old: run it twice)",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() == 3 && a[1] == "seed") {
                         particles.reseed(static_cast<uint32_t>(std::strtoul(a[2].c_str(), nullptr, 10)));
                         return out.print("particles: seeded " + a[2]);
                       }
                       if (a.size() == 2 && a[1] == "reload") {
                         loadKinds();
                         return out.print(std::format("{} kinds", particles.kinds().list.size()));
                       }
                       renderer_.askParticleStats();
                       out.print(renderer_.particleStats());
                       out.print(std::format("emitted {} from the CPU, {} waiting, {} emitters", particles.emitted(), particles.pending(),
                                             particles.emitterCount()));
                       for (const auto& t : renderer_.timings()) {
                         if (t.name == "particles") out.print(std::format("the particles pass: {:.3f} ms (the draw is in terrain's)", t.ms));
                       }
                     });
  console.addCommand("burst", "burst <kind> [count] [x y z]",
                     "particles of a kind thrown up at a point (default: by the player, 20 of them)",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() < 2 || (a.size() != 2 && a.size() != 3 && a.size() != 6)) {
                         return out.fail("usage: burst <kind> [count] [x y z]");
                       }
                       const int kind = particles.kind(a[1]);
                       if (kind < 0) return out.fail("no kind " + a[1] + " (assets/particles/kinds.json)");
                       ParticleBurst b;
                       b.kind = kind;
                       b.count = a.size() >= 3 ? std::max(1, std::atoi(a[2].c_str())) : 20;
                       b.at = a.size() == 6 ? Vec3{std::atof(a[3].c_str()), std::atof(a[4].c_str()), std::atof(a[5].c_str())}
                                            : player_ + Vec3{0, 0.6, 0};
                       b.velocity = {0, 1.8, 0};
                       b.spread = 0.8;
                       b.radius = 0.15;
                       // A material's tint: what's under the point.
                       const Vec3 under = b.at - Vec3{0, 1.0, 0};
                       const int tx = static_cast<int>(std::floor(under.x / kBlockMetres + 0.5));
                       const int ty = static_cast<int>(std::floor(under.y / kBlockMetres + 0.5));
                       const int tz = static_cast<int>(std::floor(under.z / kBlockMetres + 0.5));
                       if (const Block* blk = world_.block(tx, ty, tz)) b.material = blk->first().material;
                       particles.burst(b);
                       out.print(std::format("{} {} at {:.2f} {:.2f} {:.2f}", b.count, a[1], b.at.x, b.at.y, b.at.z));
                     });
}

void Effects::loadMaterials() {
  std::string error;
  std::vector<std::string> warnings;
  const std::filesystem::path file = assetsDir_ / "materials.json";
  if (!loadMaterialProps(file, &error, &warnings)) {
    log::warn("materials: {} (the built-in defaults stand)", error);
  } else {
    for (const std::string& w : warnings) log::info("materials: {}", w);
    log::info("materials: read {}", file.string());
  }
  // The model sidecars: assets/objects/<folder>/materials.json, {"<model>": "<material>"}; a model's
  // name is its path's ("decor/chair.bbmodel" is decor_chair), a sidecar names it whole or by its file's stem.
  std::vector<std::pair<std::string, MaterialId>> models;
  std::error_code ec;
  const std::filesystem::path objects = assetsDir_ / "objects";
  for (auto it = std::filesystem::recursive_directory_iterator(objects, ec); !ec && it != std::filesystem::end(it); it.increment(ec)) {
    if (!it->is_regular_file(ec) || it->path().filename() != "materials.json") continue;
    bool ok = false;
    const std::string text = readText(it->path(), &ok);
    const std::optional<JsonValue> json = parseJson(text);
    if (!ok || !json || !json->isObject()) {
      log::warn("materials: {} isn't a JSON object", it->path().string());
      continue;
    }
    std::string folder = std::filesystem::relative(it->path().parent_path(), objects, ec).generic_string();
    std::replace(folder.begin(), folder.end(), '/', '_');
    for (const auto& [name, v] : json->asObject()) {
      if (!v.isString()) continue;
      const std::string full = name.find('_') != std::string::npos || folder.empty() || folder == "." ? name : folder + "_" + name;
      models.push_back({full, materialId(v.asString())});
    }
  }
  setModelMaterials(std::move(models));
}

void Effects::loadKinds() {
  bool ok = false;
  const std::filesystem::path file = assetsDir_ / "particles" / "kinds.json";
  const std::string text = readText(file, &ok);
  std::string error;
  std::optional<ParticleKinds> kinds = ok ? parseParticleKinds(text, &error) : std::nullopt;
  if (!kinds) {
    log::warn("particles: {}: {}", file.string(), ok ? error : std::string("can't be read"));
    return;
  }
  for (const std::string& w : kinds->warnings) log::warn("particles: {}", w);
  ParticleArt art = loadParticleArt(assetsDir_ / "textures" / "particles", *kinds);
  for (const std::string& p : art.problems) log::warn("particles: {}", p);
  log::info("particles: {} kinds, {} art layers", kinds->list.size(), art.layers - 1);
  particles.setKinds(std::move(*kinds), std::move(art));
}

std::string Effects::fileStamps() const {
  std::string s = fileStamp(assetsDir_ / "materials.json") + "|" + fileStamp(assetsDir_ / "particles" / "kinds.json") + "|" +
                  folderStamp(assetsDir_ / "textures" / "particles");
  std::error_code ec;
  for (auto it = std::filesystem::recursive_directory_iterator(assetsDir_ / "objects", ec); !ec && it != std::filesystem::end(it);
       it.increment(ec)) {
    if (it->path().filename() == "materials.json") s += "|" + it->path().generic_string() + fileStamp(it->path());
  }
  return s;
}

void Effects::checkFiles() {
  const std::string now = fileStamps();
  if (now == stamps_) return;
  stamps_ = now;
  loadMaterials();
  loadKinds();
}

void Effects::landed(const Vec3& foot, double speed, const Vec3& way) {
  // The part under the foot: the tile a little below the sole, and in it the Grid cell's part.
  const Vec3 under = foot - Vec3{0, 0.2, 0};
  const int tx = static_cast<int>(std::floor(under.x / kBlockMetres + 0.5));
  const int ty = static_cast<int>(std::floor(under.y / kBlockMetres + 0.5));
  const int tz = static_cast<int>(std::floor(under.z / kBlockMetres + 0.5));
  const Block* b = world_.block(tx, ty, tz);
  if (!b) return;
  const double cell = kBlockMetres / kGrid;
  const auto at = [&](double v, int t) { return std::clamp(static_cast<int>(std::floor((v - (t * kBlockMetres - kBlockMetres / 2)) / cell)), 0, kGrid - 1); };
  const int c = cellAt(at(under.x, tx), at(under.y, ty), at(under.z, tz));
  MaterialId material = b->first().material;
  for (const Part& p : b->view()) {
    if (partSolidCells(p).test(static_cast<size_t>(c))) {
      material = p.material;
      break;
    }
  }
  const MaterialProps props = materialProps(material);
  // A walk 1, a sprint up to 2.5 at 8 m/s.
  const double pace = 1.0 + 1.5 * std::clamp((speed - 4.0) / 4.0, 0.0, 1.0);
  const double amount = props.dustLevel() * 1.1 * pace * dustAmount_.getFloat();
  Rng rng = Rng::fromParts({0xD057u, dustSeed_++});
  const int count = static_cast<int>(std::floor(amount + rng.real()));
  if (count <= 0) return;
  ParticleBurst burst;
  burst.kind = particles.kind("dust");
  if (burst.kind < 0) return;
  burst.at = foot - Vec3{0, 0.04, 0};
  // Up and back off the foot, faster at a sprint.
  burst.velocity = Vec3{0, 0.7, 0} * pace + way * (-0.35 * pace);
  burst.spread = 0.3;
  burst.speedJitter = 0.3;
  burst.radius = 0.06;
  burst.count = count;
  burst.material = material;
  particles.burst(burst);
}

void Effects::update(const Character& player, const GaitState* gait, double dt) {
  // His way over the ground this frame: the dust goes back off it.
  const Vec3 moved = player.walker.position - player_;
  const double run = std::hypot(moved.x, moved.z);
  if (run > 1e-4) way_ = {moved.x / run, 0, moved.z / run};
  player_ = player.walker.position;
  particles.enabled = enabled_.getBool();
  particles.tick(dt);
  if (!gait) {
    down_ = {true, true};
    return;
  }
  for (size_t i = 0; i < 2; ++i) {
    const GaitFoot& f = gait->feet[i];
    if (f.down && !down_[i] && gait->speed > 0.3) landed(f.at, gait->speed, way_);
    down_[i] = f.down;
  }
}

void Effects::scene() {
  const std::string& v = view_.getString();
  const int view = v == "kind" ? 1 : v == "light" ? 2 : v == "rest" ? 3 : 0;
  const std::string& m = materialView_.getString();
  const int matView = m == "flammability" ? 1 : m == "porosity" ? 2 : m == "hardness" ? 3 : m == "dust" ? 4 : 0;
  renderer_.setParticles(&particles, static_cast<uint32_t>(max_.getInt()), enabled_.getBool(), view, matView);
}

}  // namespace bxbe
