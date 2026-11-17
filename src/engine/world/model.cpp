#include "engine/world/model.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <regex>

#include "engine/json.h"
#include "engine/render/textures.h"
#include "engine/world/ground.h"
#include "engine/world/world.h"

namespace bxbe {
namespace {

constexpr double kEps = 1e-3;

// Blockbench's faces (north is -z, east +x) and how a face's uv runs over it:
// u right and v down, seen from outside. u, v: the axis each runs along;
// rev: against the coordinate (index = max - 1 - m).
struct BBFace {
  const char* name;
  int dir, u;
  bool uRev;
  int v;
  bool vRev;
};
constexpr BBFace kBBFaces[6] = {{"east", 0, 2, true, 1, true},   {"west", 1, 2, false, 1, true},
                                {"up", 2, 0, false, 2, false},   {"down", 3, 0, false, 2, true},
                                {"south", 4, 0, false, 1, true}, {"north", 5, 0, true, 1, true}};

int dirIndex(const std::array<int, 3>& n) {
  for (int d = 0; d < 6; ++d) {
    if (kFaceDirs[d] == n) return d;
  }
  return -1;
}

AxisMap axisMap(double a0, double a1, int lo, int hi, bool rev, int axis) {
  const int start = a1 >= a0 ? static_cast<int>(std::lround(a0)) : static_cast<int>(std::lround(a0)) - 1;
  const int dir = a1 >= a0 ? 1 : -1;
  return rev ? AxisMap{axis, start + dir * (hi - 1), -dir} : AxisMap{axis, start - dir * lo, dir};
}

double num(const JsonValue* v, double fallback) { return v && v->isNumber() ? v->asNumber() : fallback; }

std::vector<uint8_t> base64(std::string_view s) {
  static const std::string kAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::vector<uint8_t> out;
  uint32_t acc = 0;
  int bits = 0;
  for (char c : s) {
    const size_t k = kAlphabet.find(c);
    if (k == std::string::npos) continue;  // = padding, whitespace
    acc = (acc << 6) | static_cast<uint32_t>(k);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFF));
    }
  }
  return out;
}

double linearOf(double srgb) { return srgb <= 0.04045 ? srgb / 12.92 : std::pow((srgb + 0.055) / 1.055, 2.4); }

std::string utf8(const std::filesystem::path& p) {
  const std::u8string s = p.u8string();
  return std::string(s.begin(), s.end());
}

}  // namespace

CubeTransform quarterTurn(int axis, int turns, const std::array<double, 3>& pivot, bool* exact) {
  const int b = (axis + 1) % 3, c = (axis + 2) % 3;
  CubeTransform t;
  for (int k = 0; k < ((turns % 4) + 4) % 4; ++k) {
    // One turn: coordinate b goes to c, and c to -b.
    for (auto& m : t.axisOf) {
      if (m[0] == b) {
        m[0] = c;
      } else if (m[0] == c) {
        m[0] = b;
        m[1] = -m[1];
      }
    }
  }
  // Through the pivot: target = pivot + R (source - pivot).
  for (int a = 0; a < 3; ++a) {
    const double p = pivot[t.axisOf[a][0]] - t.axisOf[a][1] * pivot[a];
    t.p[t.axisOf[a][0]] = static_cast<int>(std::lround(p));
    if (exact && std::abs(p - std::round(p)) > 1e-6) *exact = false;
  }
  return t;
}

ModelBox transformBox(const ModelBox& box, const CubeTransform& t) {
  ModelBox out;
  for (int a = 0; a < 3; ++a) {
    const auto [b, s] = t.axisOf[a];
    if (s > 0) {
      out.min[b] = t.p[b] + box.min[a];
      out.max[b] = t.p[b] + box.max[a];
    } else {
      out.min[b] = t.p[b] - box.max[a];
      out.max[b] = t.p[b] - box.min[a];
    }
  }
  return out;
}

ModelCube transformCube(const ModelCube& cube, const CubeTransform& t) {
  ModelCube out = cube;
  const ModelBox b = transformBox({cube.min, cube.max}, t);
  out.min = b.min;
  out.max = b.max;
  for (int wd = 0; wd < 6; ++wd) {
    // The source face that now faces wd: source normal a = s x target normal b.
    std::array<int, 3> sn{};
    for (int a = 0; a < 3; ++a) sn[a] = t.axisOf[a][1] * kFaceDirs[wd][t.axisOf[a][0]];
    const auto& f = cube.faces[dirIndex(sn)];
    if (!f) {
      out.faces[wd].reset();
      continue;
    }
    // Source texel m from target texel w: s > 0, m = w - p; s < 0, m = p - 1 - w.
    const auto conv = [&](const AxisMap& m) {
      const auto [tb, s] = t.axisOf[m.axis];
      const int p = t.p[tb];
      return s > 0 ? AxisMap{tb, m.o - m.d * p, m.d} : AxisMap{tb, m.o + m.d * (p - 1), -m.d};
    };
    out.faces[wd] = ModelFace{conv(f->u), conv(f->v), f->baked};
  }
  return out;
}

std::optional<Model> parseBBModel(std::string_view text, const std::string& name, const std::filesystem::path& dir,
                                  std::string* error) {
  const std::optional<JsonValue> parsed = parseJson(text);
  if (!parsed || !parsed->isObject()) {
    if (error) *error = "not a .bbmodel (no JSON object)";
    return std::nullopt;
  }
  const JsonValue& json = *parsed;
  Model m;
  m.name = name;
  const auto warn = [&](std::string s) { m.warnings.push_back(std::move(s)); };

  // The texture: the albedo (not _n, _s or _e), from its file, else embedded.
  const JsonValue* texs = json.get("textures");
  const JsonValue* albedo = nullptr;
  int albedoIndex = -1;
  if (texs && texs->isArray()) {
    for (size_t i = 0; i < texs->asArray().size(); ++i) {
      const JsonValue& t = texs->asArray()[i];
      const JsonValue* n = t.get("name");
      std::string base = n && n->isString() ? n->asString() : "";
      if (base.size() > 4 && base.ends_with(".png")) base.resize(base.size() - 4);
      if (base.ends_with("_n") || base.ends_with("_s") || base.ends_with("_e")) continue;
      albedo = &t;
      albedoIndex = static_cast<int>(i);
      break;
    }
  }
  if (albedo) {
    bool read = false;
    if (const JsonValue* rel = albedo->get("relative_path"); rel && rel->isString() && !rel->asString().empty()) {
      const std::filesystem::path file = (dir / std::filesystem::path(std::u8string(
                                                    reinterpret_cast<const char8_t*>(rel->asString().data()),
                                                    rel->asString().size())))
                                             .lexically_normal();
      read = readPng(file, &m.rgba, &m.width, &m.height);
    }
    if (!read) {
      if (const JsonValue* src = albedo->get("source"); src && src->isString()) {
        const std::string& s = src->asString();
        const size_t comma = s.find(',');
        if (comma != std::string::npos && s.compare(0, 5, "data:") == 0) {
          const std::vector<uint8_t> png = base64(std::string_view(s).substr(comma + 1));
          read = decodePng(png.data(), png.size(), &m.rgba, &m.width, &m.height);
        }
      }
      if (read) warn("its texture file isn't there: drawn from the copy in the model");
    }
    if (!read) {
      warn("its texture can't be read: drawn white");
      m.width = m.height = 1;
      m.rgba.assign(4, 255);
    }
  } else {
    warn("no albedo texture: drawn white");
    m.width = m.height = 1;
    m.rgba.assign(4, 255);
  }

  // UV units to pixels. Taller than its uv space by a whole number of frames: animated.
  const JsonValue* res = json.get("resolution");
  const double uvw = num(albedo ? albedo->get("uv_width") : nullptr, num(res ? res->get("width") : nullptr, m.width));
  const double uvh = num(albedo ? albedo->get("uv_height") : nullptr, num(res ? res->get("height") : nullptr, m.height));
  const double su = uvw > 0 ? m.width / uvw : 1;
  double sv = uvh > 0 ? m.height / uvh : 1;
  m.frameHeight = m.height;
  if (uvh > 0 && std::abs(sv - su) > kEps) {
    const double frameH = uvh * su;
    const double frames = m.height / frameH;
    if (frameH >= 1 && std::abs(frames - std::round(frames)) < kEps && frames >= 2) {
      m.frames = static_cast<int>(std::lround(frames));
      m.frameHeight = static_cast<int>(std::lround(frameH));
      const double fps = num(albedo ? albedo->get("fps") : nullptr, 7);
      const double frameTime = num(albedo ? albedo->get("frame_time") : nullptr, 1);
      m.frameSeconds = fps > 0 ? std::max(frameTime, 1.0) / fps : 0.25;
      sv = su;
    }
  }
  if (std::abs(su - 1) > kEps || std::abs(sv - 1) > kEps) {
    warn(std::format("its texture is {} x {} pixels a uv unit; one is expected", su, sv));
  }
  const int ownHeight = m.height;  // baked faces go below

  // Faces turned a quarter, or not their own size, are baked: resampled into
  // a rectangle of their own size, shelf-packed below the texture.
  struct Bake {
    std::array<int, 2> to, size;
    std::array<double, 4> uv;
    int rot;
  };
  std::vector<Bake> bakes;
  int shelfX = 0, shelfY = m.height, shelfH = 0, shelfW = m.width;
  const auto place = [&](int w, int h) {
    if (shelfX + w > shelfW && shelfX > 0) {
      shelfX = 0;
      shelfY += shelfH;
      shelfH = 0;
    }
    const std::array<int, 2> at{shelfX, shelfY};
    shelfX += w;
    shelfH = std::max(shelfH, h);
    shelfW = std::max(shelfW, w);
    return at;
  };
  const auto snap = [&](double v, const std::string& what) {
    const double r = std::round(v);
    if (std::abs(v - r) > kEps) warn(std::format("{} is {}, off the unit grid: snapped to {}", what, v, r));
    return static_cast<int>(r);
  };
  const auto triple = [&](const JsonValue* v, const std::string& what) {
    std::array<int, 3> out{};
    if (v && v->isArray() && v->asArray().size() >= 3) {
      for (int a = 0; a < 3; ++a) out[a] = snap(num(&v->asArray()[a], 0), what);
    }
    return out;
  };
  static const std::regex kLightCube(R"(^lightSource(?:_(\d+))?$)", std::regex::icase);
  double lightR = 0, lightG = 0, lightB = 0;
  int lightPixels = 0;
  Vec3 lightSum;
  int lightCubes = 0;

  const JsonValue* elements = json.get("elements");
  for (const JsonValue& el : elements && elements->isArray() ? elements->asArray() : JsonValue::Array{}) {
    const JsonValue* nameV = el.get("name");
    const std::string elName = nameV && nameV->isString() ? nameV->asString() : "";
    const std::string label = "\"" + elName + "\"";
    const JsonValue* typeV = el.get("type");
    const std::string type = typeV && typeV->isString() ? typeV->asString() : "cube";
    if (type == "bounding_box") {
      m.bounds.push_back({triple(el.get("from"), label + " from"), triple(el.get("to"), label + " to")});
      continue;
    }
    if (type != "cube") {
      warn(std::format("{}: {} elements aren't supported: skipped", label, type));
      continue;
    }
    if (const JsonValue* ex = el.get("export"); ex && ex->isBool() && !ex->asBool()) continue;
    if (const JsonValue* inf = el.get("inflate"); inf && inf->isNumber() && inf->asNumber() != 0) {
      warn(std::format("{}: inflate {} is off the texel grid: ignored", label, inf->asNumber()));
    }
    ModelCube cube;
    cube.name = elName;
    cube.min = triple(el.get("from"), label + " corner");
    cube.max = triple(el.get("to"), label + " corner");
    for (int a = 0; a < 3; ++a) {
      if (cube.min[a] > cube.max[a]) std::swap(cube.min[a], cube.max[a]);
    }

    // Rotation: quarter turns on any axes, x then y then z (Blockbench's order).
    std::array<int, 3> turns{};
    bool skip = false;
    if (const JsonValue* rot = el.get("rotation"); rot && rot->isArray() && rot->asArray().size() >= 3) {
      for (int a = 0; a < 3 && !skip; ++a) {
        const double angle = num(&rot->asArray()[a], 0);
        if (std::abs(angle) < kEps) continue;
        const double q = angle / 90;
        if (std::abs(q - std::round(q)) > kEps) {
          const double steps = angle / 22.5;
          warn(std::format("{}: rotation {} is {}: skipped", label, angle,
                           std::abs(steps - std::round(steps)) < kEps ? "agreed but not drawn yet" : "not a multiple of 22.5"));
          skip = true;
        }
        turns[a] = static_cast<int>(std::lround(q));
      }
    }
    if (skip) continue;

    for (const BBFace& spec : kBBFaces) {
      const JsonValue* faces = el.get("faces");
      const JsonValue* face = faces ? faces->get(spec.name) : nullptr;
      if (!face) continue;
      const JsonValue* tex = face->get("texture");
      const JsonValue* uv = face->get("uv");
      if (!tex || tex->isNull() || !uv || !uv->isArray() || uv->asArray().size() < 4) continue;
      if (albedoIndex >= 0 && tex->isNumber() && static_cast<int>(tex->asNumber()) != albedoIndex) {
        warn(std::format("{} {}: uses a second texture: drawn from the first", label, spec.name));
      }
      const double faceRot = num(face->get("rotation"), 0);
      if (std::fmod(faceRot, 90) != 0) warn(std::format("{} {}: uv rotation {}: drawn at the nearest quarter", label, spec.name, faceRot));
      const int r = ((static_cast<int>(std::lround(faceRot / 90)) % 4) + 4) % 4;
      const auto& a = uv->asArray();
      double u0 = num(&a[0], 0) * su, v0 = num(&a[1], 0) * sv, u1 = num(&a[2], 0) * su, v1 = num(&a[3], 0) * sv;
      if (r == 2) std::swap(u0, u1), std::swap(v0, v1);  // a half turn: the uv run backwards both ways
      const int du = cube.max[spec.u] - cube.min[spec.u], dv = cube.max[spec.v] - cube.min[spec.v];
      if (du <= 0 || dv <= 0) continue;
      const bool fits = r % 2 == 0 && std::abs(std::abs(u1 - u0) - du) <= kEps && std::abs(std::abs(v1 - v0) - dv) <= kEps;
      if (!fits) {
        const auto at = place(du, dv);
        bakes.push_back({at, {du, dv}, {u0, v0, u1, v1}, r});
        u0 = at[0], v0 = at[1], u1 = at[0] + du, v1 = at[1] + dv;
      }
      cube.faces[spec.dir] = ModelFace{axisMap(u0, u1, cube.min[spec.u], cube.max[spec.u], spec.uRev, spec.u),
                                       axisMap(v0, v1, cube.min[spec.v], cube.max[spec.v], spec.vRev, spec.v), !fits};
      cube.rects.push_back({static_cast<int>(std::lround(std::min(u0, u1))), static_cast<int>(std::lround(std::min(v0, v1))),
                            static_cast<int>(std::lround(std::max(u0, u1))), static_cast<int>(std::lround(std::max(v0, v1)))});
    }

    std::smatch lm;
    if (std::regex_match(elName, lm, kLightCube)) {
      cube.light = true;
      if (lm[1].matched) {
        const int level = std::stoi(lm[1].str());
        m.lightTiles = std::max(m.lightTiles.value_or(0), level);
      } else if (!m.lightTiles) {
        m.lightTiles = 8;
      }
    }
    if (std::any_of(turns.begin(), turns.end(), [](int t) { return t != 0; })) {
      std::array<double, 3> pivot{};
      const JsonValue* o = el.get("origin");
      if (o && o->isArray() && o->asArray().size() >= 3) {
        for (int a = 0; a < 3; ++a) pivot[a] = num(&o->asArray()[a], 0);
      }
      bool exact = true;
      for (int a = 0; a < 3; ++a) {
        if (turns[a]) cube = transformCube(cube, quarterTurn(a, turns[a], pivot, &exact));
      }
      if (!exact) {
        warn(std::format("{} pivot {} {} {} turns it off the unit grid: snapped", label, pivot[0], pivot[1], pivot[2]));
      }
    }
    if (cube.light) {
      lightSum += Vec3{(cube.min[0] + cube.max[0]) / 2.0, (cube.min[1] + cube.max[1]) / 2.0, (cube.min[2] + cube.max[2]) / 2.0};
      ++lightCubes;
    }
    m.cubes.push_back(std::move(cube));
  }

  // The baked faces' room below the texture, then their pixels.
  if (!bakes.empty()) {
    if (m.frames > 1) warn("faces turned or stretched on an animated texture show its first frame");
    const int w = shelfW, h = shelfY + shelfH;
    std::vector<uint8_t> grown(static_cast<size_t>(w) * h * 4, 0);
    for (int y = 0; y < m.height; ++y) {
      std::copy_n(&m.rgba[static_cast<size_t>(y) * m.width * 4], m.width * 4, &grown[static_cast<size_t>(y) * w * 4]);
    }
    for (const Bake& b : bakes) {
      for (int j = 0; j < b.size[1]; ++j) {
        for (int i = 0; i < b.size[0]; ++i) {
          const double s = (i + 0.5) / b.size[0], t = (j + 0.5) / b.size[1];
          const double ua = b.rot == 1 ? t : b.rot == 3 ? 1 - t : s;
          const double vb = b.rot == 1 ? 1 - s : b.rot == 3 ? s : t;
          const int x = std::clamp(static_cast<int>(std::floor(b.uv[0] + (b.uv[2] - b.uv[0]) * ua)), 0, m.width - 1);
          const int y = std::clamp(static_cast<int>(std::floor(b.uv[1] + (b.uv[3] - b.uv[1]) * vb)), 0, ownHeight - 1);
          std::copy_n(&grown[(static_cast<size_t>(y) * w + x) * 4], 4,
                      &grown[(static_cast<size_t>(b.to[1] + j) * w + b.to[0] + i) * 4]);
        }
      }
    }
    m.rgba = std::move(grown);
    m.width = w;
    m.height = h;
  }

  // The light's colour: its cubes' own pixels (first frame), transparent left
  // out, scaled so its brightest channel is full; then linear.
  if (lightCubes) {
    for (const ModelCube& c : m.cubes) {
      if (!c.light) continue;
      for (const auto& r : c.rects) {
        for (int y = std::max(r[1], 0); y < std::min(r[3], m.height); ++y) {
          for (int x = std::max(r[0], 0); x < std::min(r[2], m.width); ++x) {
            const uint8_t* p = &m.rgba[(static_cast<size_t>(y) * m.width + x) * 4];
            if (p[3] < 8) continue;
            lightR += p[0], lightG += p[1], lightB += p[2];
            ++lightPixels;
          }
        }
      }
    }
    const double peak = std::max({lightR, lightG, lightB});
    if (lightPixels && peak > 0) {
      m.lightColour = {linearOf(lightR / peak), linearOf(lightG / peak), linearOf(lightB / peak)};
    }
    m.lightAt = lightSum * (1.0 / lightCubes);
  }
  return m;
}

std::optional<Model> loadBBModel(const std::filesystem::path& file, const std::string& name, std::string* error) {
  std::ifstream in(file, std::ios::binary);
  if (!in) {
    if (error) *error = "can't be opened";
    return std::nullopt;
  }
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  return parseBBModel(text, name, file.parent_path(), error);
}

void ModelLibrary::load(const std::filesystem::path& dir) {
  models_.clear();
  errors_.clear();
  ++generation_;
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) return;
  for (auto it = std::filesystem::recursive_directory_iterator(dir, ec); !ec && it != std::filesystem::recursive_directory_iterator();
       it.increment(ec)) {
    if (!it->is_regular_file() || it->path().extension() != ".bbmodel") continue;
    std::string name;
    const std::filesystem::path rel = std::filesystem::relative(it->path(), dir).replace_extension();
    for (const auto& part : rel) {
      name += (name.empty() ? "" : "_") + utf8(part);
    }
    std::string error;
    if (std::optional<Model> m = loadBBModel(it->path(), name, &error)) {
      const std::u8string generic = rel.generic_u8string();
      m->path.assign(generic.begin(), generic.end());
      models_.insert_or_assign(name, std::move(*m));
    } else {
      errors_.push_back(std::format("{}: {}", name, error));
    }
  }
}

const Model* ModelLibrary::find(std::string_view name) const {
  const auto it = models_.find(name);
  return it == models_.end() ? nullptr : &it->second;
}

namespace {
// Grid cell n of a tile (0..26) as its column and level: x + 3 y + 9 z.
std::array<int, 3> tileCellOf(int n) { return {n % 3, (n / 3) % 3, n / 9}; }
}  // namespace

std::array<int, 3> standOrigin(const World& world, int x, int y, int z, int n) {
  const auto [gx, gy, gz] = tileCellOf(n);
  (void)gy;
  const Block* block = world.block(x, y, z);
  const double level = block ? y + surfaceOr(block, (gx + 0.5) / 3, (gz + 0.5) / 3)
                             : surfaceLevel(world, x, y, z);
  return {x * kModelUnits + (gx - 1) * 8, static_cast<int>(std::lround(level * kModelUnits)) - kModelUnits / 2,
          z * kModelUnits + (gz - 1) * 8};
}

std::array<int, 3> wallOrigin(int x, int y, int z, char wall, int n) {
  const bool alongZ = wall == 'E' || wall == 'W';  // the wall is east or west: n runs along z
  const auto [gx, gy, gz] = tileCellOf(n);
  return {x * kModelUnits + (alongZ ? 0 : (gx - 1) * 8), y * kModelUnits - kModelUnits / 2 + gy * 8,
          z * kModelUnits + (alongZ ? (gz - 1) * 8 : 0)};
}

PlacedModel placeModel(const Model& model, const std::array<int, 3>& origin, int yaw) {
  CubeTransform t = quarterTurn(1, yaw);
  for (int b = 0; b < 3; ++b) t.p[b] += origin[b];
  PlacedModel p;
  p.name = model.name;
  p.model = &model;
  p.origin = origin;
  p.yaw = yaw;
  for (const ModelCube& c : model.cubes) p.cubes.push_back(transformCube(c, t));
  for (const ModelBox& b : model.bounds) p.bounds.push_back(transformBox(b, t));
  return p;
}

void ModelPlacements::rebuild(World& world, const ModelLibrary& library) {
  placed.clear();
  missing.clear();
  ++revision;
  world.solids.clear();
  if (!world.models.isArray()) return;
  static const std::map<char, int> kWallYaw{{'N', 0}, {'W', 1}, {'S', 2}, {'E', 3}};  // north turned to it
  const auto& rows = world.models.asArray();
  for (size_t ri = 0; ri < rows.size(); ++ri) {
    const JsonValue& row = rows[ri];
    if (!row.isArray() || row.asArray().size() < 5 || !row.asArray()[0].isString()) continue;
    const auto& r = row.asArray();
    const std::string& name = r[0].asString();
    const Model* model = library.find(name);
    if (!model) {
      if (std::find(missing.begin(), missing.end(), name) == missing.end()) missing.push_back(name);
      continue;
    }
    const int x = static_cast<int>(num(&r[1], 0)), y = static_cast<int>(num(&r[2], 0)), z = static_cast<int>(num(&r[3], 0));
    const int n = r.size() >= 7 && r[6].isNumber() ? static_cast<int>(r[6].asNumber()) : kModelCentre;
    std::optional<char> wall;
    if (r.size() >= 6 && r[5].isString() && !r[5].asString().empty() && kWallYaw.contains(r[5].asString()[0])) {
      wall = r[5].asString()[0];
    }
    PlacedModel p = wall ? placeModel(*model, wallOrigin(x, y, z, *wall, n), kWallYaw.at(*wall))
                         : placeModel(*model, standOrigin(world, x, y, z, n), static_cast<int>(num(&r[4], 0)));
    p.block = {x, y, z};
    p.wall = wall;
    p.n = n;
    p.row = ri;
    for (const ModelBox& b : p.bounds) {
      std::array<double, 3> lo{}, hi{};
      for (int a = 0; a < 3; ++a) lo[a] = b.min[a] * kModelTexelMetres, hi[a] = b.max[a] * kModelTexelMetres;
      world.solids.addBox(lo, hi);
    }
    placed.push_back(std::move(p));
  }
}

std::vector<Light> ModelPlacements::lights() const {
  std::vector<Light> out;
  for (const PlacedModel& p : placed) {
    if (!p.model->lightTiles) continue;
    Vec3 sum;
    int count = 0;
    for (const ModelCube& c : p.cubes) {
      if (!c.light) continue;
      sum += Vec3{(c.min[0] + c.max[0]) / 2.0, (c.min[1] + c.max[1]) / 2.0, (c.min[2] + c.max[2]) / 2.0};
      ++count;
    }
    if (!count) continue;
    Light l;
    l.at = sum * (kModelTexelMetres / count);
    l.colour = p.model->lightColour;
    l.reachFeet = *p.model->lightTiles * kFeetPerTile;
    l.brightFeet = l.reachFeet / 2;
    l.tile = {p.block[0], p.block[1], p.block[2]};
    l.kind = p.name;
    out.push_back(l);
  }
  return out;
}

std::vector<ModelBox> ModelPlacements::boxes() const {
  std::vector<ModelBox> out;
  for (const PlacedModel& p : placed) {
    for (const ModelCube& c : p.cubes) {
      if (!c.light) out.push_back({c.min, c.max});
    }
  }
  return out;
}

}  // namespace bxbe
