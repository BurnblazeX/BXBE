#include "engine/world/model.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <iterator>
#include <regex>
#include <unordered_map>
#include <unordered_set>

#include "engine/json.h"
#include "engine/world/trees.h"
#include "engine/render/textures.h"
#include "engine/world/ground.h"
#include "engine/world/trees.h"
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
    out.faces[wd] = ModelFace{conv(f->u), conv(f->v), f->baked, f->wrap};
  }
  return out;
}

BBTextures readBBTextures(const JsonValue& json, const std::filesystem::path& dir, std::vector<std::string>& warnings) {
  BBTextures out;
  const auto warn = [&](std::string s) { warnings.push_back(std::move(s)); };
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
      read = readPng(file, &out.rgba, &out.width, &out.height);
    }
    if (!read) {
      if (const JsonValue* src = albedo->get("source"); src && src->isString()) {
        const std::string& s = src->asString();
        const size_t comma = s.find(',');
        if (comma != std::string::npos && s.compare(0, 5, "data:") == 0) {
          const std::vector<uint8_t> png = base64(std::string_view(s).substr(comma + 1));
          read = decodePng(png.data(), png.size(), &out.rgba, &out.width, &out.height);
        }
      }
      if (read) warn("its texture file isn't there: drawn from the copy in the model");
    }
    if (!read) {
      warn("its texture can't be read: drawn white");
      out.width = out.height = 1;
      out.rgba.assign(4, 255);
    }
  } else {
    warn("no albedo texture: drawn white");
    out.width = out.height = 1;
    out.rgba.assign(4, 255);
  }

  // LabPBR's companions (render/textures.h): the texture named <albedo>_n /
  // _s in the model, else the file beside the albedo's; the albedo's size, or left out.
  if (albedo) {
    const JsonValue* an = albedo->get("name");
    std::string albedoBase = an && an->isString() ? an->asString() : "";
    if (albedoBase.size() > 4 && albedoBase.ends_with(".png")) albedoBase.resize(albedoBase.size() - 4);
    const JsonValue* rel = albedo->get("relative_path");
    const std::string relPath = rel && rel->isString() ? rel->asString() : "";
    for (const char* suffix : {"_n", "_s"}) {
      std::vector<uint8_t>& to = suffix[1] == 'n' ? out.normals : out.specular;
      int w = 0, h = 0;
      bool read = false;
      for (size_t i = 0; texs && i < texs->asArray().size() && !read; ++i) {
        const JsonValue& t = texs->asArray()[i];
        const JsonValue* n = t.get("name");
        std::string base = n && n->isString() ? n->asString() : "";
        if (base.size() > 4 && base.ends_with(".png")) base.resize(base.size() - 4);
        if (albedoBase.empty() || base != albedoBase + suffix) continue;
        if (const JsonValue* r = t.get("relative_path"); r && r->isString() && !r->asString().empty()) {
          read = readPng((dir / std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(r->asString().data()),
                                                                    r->asString().size())))
                             .lexically_normal(),
                         &to, &w, &h);
        }
        if (!read) {
          if (const JsonValue* src = t.get("source"); src && src->isString()) {
            const std::string& sv = src->asString();
            const size_t comma = sv.find(',');
            if (comma != std::string::npos && sv.compare(0, 5, "data:") == 0) {
              const std::vector<uint8_t> png = base64(std::string_view(sv).substr(comma + 1));
              read = decodePng(png.data(), png.size(), &to, &w, &h);
            }
          }
        }
      }
      if (!read && !relPath.empty()) {
        std::filesystem::path file = (dir / std::filesystem::path(std::u8string(
                                                reinterpret_cast<const char8_t*>(relPath.data()), relPath.size())))
                                         .lexically_normal();
        file.replace_filename(file.stem().u8string() + std::u8string(suffix, suffix + 2) + u8".png");
        std::error_code ec;
        if (std::filesystem::is_regular_file(file, ec)) read = readPng(file, &to, &w, &h);
      }
      if (read && (w != out.width || h != out.height)) {
        warn(std::format("its {} map is {} x {}, not its texture's {} x {}: left out", suffix, w, h, out.width, out.height));
        read = false;
      }
      if (!read) to.clear();
    }
  }
  out.albedo = albedo;
  out.albedoIndex = albedoIndex;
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

  BBTextures textures = readBBTextures(json, dir, m.warnings);
  m.rgba = std::move(textures.rgba);
  m.normals = std::move(textures.normals);
  m.specular = std::move(textures.specular);
  m.width = textures.width;
  m.height = textures.height;
  const JsonValue* albedo = textures.albedo;
  const int albedoIndex = textures.albedoIndex;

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
    // Each image grown and its baked faces resampled; a normal map's normals
    // turned with them (its x along the pixels' columns, y up their rows: its
    // vector in the texture's (u, v) is (x, -y); in the bake's, its parts
    // along the baked columns' way and against its rows').
    const auto bakeInto = [&](std::vector<uint8_t>& image, bool normals) {
      if (image.empty()) return;
      std::vector<uint8_t> grown(static_cast<size_t>(w) * h * 4, 0);
      if (normals) {
        for (size_t i = 0; i < grown.size(); i += 4) grown[i] = grown[i + 1] = 128, grown[i + 2] = grown[i + 3] = 255;
      }
      for (int y = 0; y < m.height; ++y) {
        std::copy_n(&image[static_cast<size_t>(y) * m.width * 4], m.width * 4, &grown[static_cast<size_t>(y) * w * 4]);
      }
      for (const Bake& b : bakes) {
        const double su = b.uv[2] >= b.uv[0] ? 1 : -1, sv = b.uv[3] >= b.uv[1] ? 1 : -1;
        // Where a step along the baked columns (i) and rows (j) goes in the texture's (u, v).
        const double iu = b.rot == 1 ? 0 : b.rot == 3 ? 0 : su, iv = b.rot == 1 ? -sv : b.rot == 3 ? sv : 0;
        const double ju = b.rot == 1 ? su : b.rot == 3 ? -su : 0, jv = b.rot == 1 ? 0 : b.rot == 3 ? 0 : sv;
        for (int j = 0; j < b.size[1]; ++j) {
          for (int i = 0; i < b.size[0]; ++i) {
            const double s = (i + 0.5) / b.size[0], t = (j + 0.5) / b.size[1];
            const double ua = b.rot == 1 ? t : b.rot == 3 ? 1 - t : s;
            const double vb = b.rot == 1 ? 1 - s : b.rot == 3 ? s : t;
            const int x = std::clamp(static_cast<int>(std::floor(b.uv[0] + (b.uv[2] - b.uv[0]) * ua)), 0, m.width - 1);
            const int y = std::clamp(static_cast<int>(std::floor(b.uv[1] + (b.uv[3] - b.uv[1]) * vb)), 0, ownHeight - 1);
            uint8_t* to = &grown[(static_cast<size_t>(b.to[1] + j) * w + b.to[0] + i) * 4];
            std::copy_n(&grown[(static_cast<size_t>(y) * w + x) * 4], 4, to);
            if (normals) {
              const double nu = to[0] / 127.5 - 1, nv = -(1 - to[1] / 127.5);  // (x, -y)
              const double xi = nu * iu + nv * iv, yj = -(nu * ju + nv * jv);
              to[0] = static_cast<uint8_t>(std::clamp(std::lround((xi * 0.5 + 0.5) * 255), 0L, 255L));
              to[1] = static_cast<uint8_t>(std::clamp(std::lround((0.5 - yj * 0.5) * 255), 0L, 255L));
            }
          }
        }
      }
      image = std::move(grown);
    };
    bakeInto(m.normals, true);
    bakeInto(m.specular, false);
    bakeInto(m.rgba, false);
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
  trees_.clear();
  uses_.clear();
  errors_.clear();
  ++generation_;
  // The tree species' bark, beside the terrain's textures.
  for (const TreeSpecies& s : treeSpecies()) {
    Model m;
    m.name = "tree_" + s.name;
    const std::filesystem::path file = dir.parent_path() / "textures" / "terrain" / (s.bark + ".png");
    if (!readPng(file, &m.rgba, &m.width, &m.height)) {
      errors_.push_back(std::format("{}: no bark ({})", m.name, utf8(file)));
      continue;
    }
    for (const char* suffix : {"_n", "_s"}) {  // its companions, as a block's
      std::vector<uint8_t>& to = suffix[1] == 'n' ? m.normals : m.specular;
      int w = 0, h = 0;
      std::error_code mec;
      const std::filesystem::path map = file.parent_path() / (s.bark + suffix + ".png");
      if (!std::filesystem::is_regular_file(map, mec) || !readPng(map, &to, &w, &h) || w != m.width || h != m.height) to.clear();
    }
    m.frameHeight = m.height;
    trees_.insert_or_assign(m.name, std::move(m));
  }
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) return;
  for (auto it = std::filesystem::recursive_directory_iterator(dir, ec); !ec && it != std::filesystem::recursive_directory_iterator();
       it.increment(ec)) {
    if (!it->is_regular_file() || it->path().extension() != ".bbmodel") continue;
    std::string name;
    const std::filesystem::path rel = std::filesystem::relative(it->path(), dir).replace_extension();
    // Characters are rigs (world/rig.h), jointed and off the unit grid: not placed props.
    if (const std::filesystem::path top = *rel.begin(); top == "character" || top == "characters") continue;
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
  // What using them does.
  const std::filesystem::path usesFile = dir / "interact.json";
  if (std::filesystem::exists(usesFile, ec)) {
    std::ifstream in(usesFile, std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    const auto json = parseJson(text);
    if (!json || !json->isObject()) {
      errors_.push_back("interact.json: not a JSON object, like {\"decor_torch\": {\"becomes\": \"decor_torch_lit\", \"prompt\": \"Light\"}}");
    } else {
      for (const auto& [name, rule] : json->asObject()) {
        const JsonValue* becomes = rule.get("becomes");
        const JsonValue* prompt = rule.get("prompt");
        if (!becomes || !becomes->isString() || (prompt && !prompt->isString())) {
          errors_.push_back(std::format("interact.json: {} needs \"becomes\" (a model's name) and a \"prompt\"", name));
          continue;
        }
        if (!models_.contains(name)) errors_.push_back(std::format("interact.json: no model {}", name));
        if (!models_.contains(becomes->asString())) {
          errors_.push_back(std::format("interact.json: {} becomes {}, which isn't a model", name, becomes->asString()));
        }
        uses_.insert_or_assign(name, ModelUse{becomes->asString(), prompt ? prompt->asString() : "Use"});
      }
    }
  }
}

const ModelUse* ModelLibrary::use(std::string_view name) const {
  const auto it = uses_.find(name);
  return it == uses_.end() ? nullptr : &it->second;
}

const Model* ModelLibrary::find(std::string_view name) const {
  const auto it = models_.find(name);
  return it == models_.end() ? nullptr : &it->second;
}

namespace {
// Grid cell n of a tile (x + Gy + G²z) as units from the tile's centre
// along x and z, units up from its floor, and where it is in the tile (0..1
// along x and z). n < 0 (modelCentre() on an even Grid) is the tile's centre.
struct CellSpot {
  int dx = 0, dz = 0, up = 0;
  double fx = 0.5, fz = 0.5;
};
CellSpot cellSpot(int n) {
  if (n < 0) return {};
  const int cell = kModelUnits / kGrid;
  const auto [gx, gy, gz] = atCell(n);
  return {(2 * gx + 1) * cell / 2 - kModelUnits / 2, (2 * gz + 1) * cell / 2 - kModelUnits / 2, gy * cell,
          (gx + 0.5) / kGrid, (gz + 0.5) / kGrid};
}
}  // namespace

int modelCentre() { return kGrid % 2 ? cellAt(kGrid / 2, 0, kGrid / 2) : -1; }

std::array<int, 3> standOrigin(const World& world, int x, int y, int z, int n) {
  const CellSpot c = cellSpot(n);
  const Block* block = world.block(x, y, z);
  const double level = block ? y + surfaceOr(block, c.fx, c.fz) : surfaceLevel(world, x, y, z);
  return {x * kModelUnits + c.dx, static_cast<int>(std::lround(level * kModelUnits)) - kModelUnits / 2, z * kModelUnits + c.dz};
}

std::array<int, 3> wallOrigin(int x, int y, int z, char wall, int n) {
  const bool alongZ = wall == 'E' || wall == 'W';  // the wall is east or west: n runs along z
  const CellSpot c = cellSpot(n);
  return {x * kModelUnits + (alongZ ? 0 : c.dx), y * kModelUnits - kModelUnits / 2 + c.up, z * kModelUnits + (alongZ ? c.dz : 0)};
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
  // A tree's leaves: each face's direction once turned (target axis b = s x source axis a).
  int faceTo[6] = {};
  for (int f = 0; f < 6; ++f) {
    std::array<int, 3> w{};
    for (int a = 0; a < 3; ++a) w[t.axisOf[a][0]] = t.axisOf[a][1] * kFaceDirs[f][a];
    faceTo[f] = dirIndex(w);
  }
  for (const ModelLeaf& l : model.leaves) {
    ModelLeaf out = l;
    out.centre = transformBox({l.centre, l.centre}, t).min;
    out.faces = 0;
    for (int f = 0; f < 6; ++f) {
      if (l.faces & (1 << f)) out.faces |= 1 << faceTo[f];
    }
    p.leaves.push_back(out);
  }
  for (const auto& c : model.leafCells) p.leafCells.push_back(transformBox({c, c}, t).min);
  return p;
}

void ModelPlacements::rebuild(World& world, const ModelLibrary& library) {
  placed.clear();
  missing.clear();
  ++revision;
  treesGrown_ = 0;
  world.solids.clear();
  boxes_.clear();
  if (!world.models.isArray()) {
    grown_.clear();
    return;
  }
  static const std::map<char, int> kWallYaw{{'N', 0}, {'W', 1}, {'S', 2}, {'E', 3}};  // north turned to it
  const auto& rows = world.models.asArray();
  struct TreeRow {
    size_t row;
    std::string name;
    TreeName tree;
    std::array<int, 3> block;
    int yaw;
  };
  std::vector<TreeRow> trees;
  auto addSolids = [&](const PlacedModel& p) {
    for (const ModelBox& b : p.bounds) {
      std::array<double, 3> lo{}, hi{};
      for (int a = 0; a < 3; ++a) lo[a] = b.min[a] * kModelTexelMetres, hi[a] = b.max[a] * kModelTexelMetres;
      world.solids.addBox(lo, hi);
    }
  };
  auto noteMissing = [&](const std::string& name) {
    if (std::find(missing.begin(), missing.end(), name) == missing.end()) missing.push_back(name);
  };
  for (size_t ri = 0; ri < rows.size(); ++ri) {
    const JsonValue& row = rows[ri];
    if (!row.isArray() || row.asArray().size() < 5 || !row.asArray()[0].isString()) continue;
    const auto& r = row.asArray();
    const std::string& name = r[0].asString();
    const int x = static_cast<int>(num(&r[1], 0)), y = static_cast<int>(num(&r[2], 0)), z = static_cast<int>(num(&r[3], 0));
    // A tree, once the rest are placed: it grows round them.
    if (const auto tree = parseTreeName(name)) {
      if (findTreeSpecies(tree->species) && library.trees().contains("tree_" + tree->species)) {
        trees.push_back({ri, name, *tree, {x, y, z}, static_cast<int>(num(&r[4], 0))});
      } else {
        noteMissing(name);
      }
      continue;
    }
    const Model* model = library.find(name);
    if (!model) {
      noteMissing(name);
      continue;
    }
    const int n = r.size() >= 7 && r[6].isNumber() ? static_cast<int>(r[6].asNumber()) : modelCentre();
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
    addSolids(p);
    placed.push_back(std::move(p));
  }

  // The Grid cells the models take (their cubes'), for the trees to grow round.
  auto gridCode = [](int gx, int gy, int gz) {
    return ((static_cast<int64_t>(gx) + (1 << 20)) << 42) | ((static_cast<int64_t>(gy) + (1 << 20)) << 21) |
           (static_cast<int64_t>(gz) + (1 << 20));
  };
  // World texel t to its Grid cell: a block's centre at 24 x its index, 8 units a cell.
  auto gridOf = [](int t) { return static_cast<int>(std::floor((t + kModelUnits / 2) / static_cast<double>(kModelUnits / kGrid))); };
  std::unordered_set<int64_t> taken;
  for (const PlacedModel& p : placed) {
    for (const ModelCube& c : p.cubes) {
      if (c.light) continue;
      std::array<int, 3> lo{}, hi{};
      for (int a = 0; a < 3; ++a) lo[a] = gridOf(c.min[a]), hi[a] = gridOf(std::max(c.min[a], c.max[a] - 1));
      for (int gx = lo[0]; gx <= hi[0]; ++gx) {
        for (int gy = lo[1]; gy <= hi[1]; ++gy) {
          for (int gz = lo[2]; gz <= hi[2]; ++gz) taken.insert(gridCode(gx, gy, gz));
        }
      }
    }
  }
  std::vector<GrownEntry> kept;
  for (const TreeRow& tr : trees) {
    const TreeSpecies& species = *findTreeSpecies(tr.tree.species);
    const Model& bark = library.trees().find("tree_" + tr.tree.species)->second;
    const std::array<int, 3> origin = standOrigin(world, tr.block[0], tr.block[1], tr.block[2], cellAt(kGrid / 2, 0, kGrid / 2));  // a cell, so its leaves are on the Grid
    const int yaw = ((tr.yaw % 4) + 4) % 4;
    CubeTransform t = quarterTurn(1, yaw);
    for (int b = 0; b < 3; ++b) t.p[b] += origin[b];
    const int kCell = kModelUnits / kGrid;
    auto ask = [&](const std::array<int, 3>& cell) {
      const std::array<int, 3> c{cell[0] * kCell, cell[1] * kCell + kCell / 2, cell[2] * kCell};
      const std::array<int, 3> w = transformBox({c, c}, t).min;
      if (isSolidAt(world, w[0] * kModelTexelMetres, w[1] * kModelTexelMetres, w[2] * kModelTexelMetres)) return true;
      return taken.contains(gridCode(gridOf(w[0]), gridOf(w[1]), gridOf(w[2])));
    };
    // The tree grown here before, if nothing it asked about has changed.
    std::unique_ptr<Model> model;
    std::vector<std::pair<std::array<int, 3>, bool>> answers;
    for (GrownEntry& e : grown_) {
      if (!e.model || e.name != tr.name || e.origin != origin || e.yaw != yaw) continue;
      bool same = true;
      for (const auto& [cell, was] : e.answers) {
        if (ask(cell) != was) {
          same = false;
          break;
        }
      }
      if (same) {
        model = std::move(e.model);
        answers = std::move(e.answers);
      }
      break;
    }
    if (!model) {
      std::unordered_map<int64_t, bool> memo;
      const TreeBlocked blocked = [&](int x, int y, int z) {
        const int64_t k = gridCode(x, y, z);
        if (const auto it = memo.find(k); it != memo.end()) return it->second;
        const bool v = ask({x, y, z});
        memo[k] = v;
        answers.push_back({{x, y, z}, v});
        return v;
      };
      const GrownTree grownTree = growTree(species, tr.tree.seed, tr.tree.age, blocked);
      model = std::make_unique<Model>(treeModel(species, tr.name, grownTree, bark.width));
      model->width = bark.width;
      model->height = bark.height;
      model->frameHeight = bark.height;
      ++treesGrown_;
    }
    PlacedModel p = placeModel(*model, origin, yaw);
    p.block = tr.block;
    p.n = modelCentre();
    p.row = tr.row;
    addSolids(p);
    placed.push_back(std::move(p));
    kept.push_back({tr.name, origin, yaw, std::move(model), std::move(answers)});
  }
  grown_ = std::move(kept);
  boxes_ = makeBoxes();
}

std::vector<Light> ModelPlacements::lights() const {
  std::vector<Light> out;
  for (const PlacedModel& p : placed) {
    if (!p.model->lightTiles) continue;
    Vec3 sum;
    int count = 0;
    double half = 0;  // the largest light cube's half side, texels: the flame's radius
    for (const ModelCube& c : p.cubes) {
      if (!c.light) continue;
      sum += Vec3{(c.min[0] + c.max[0]) / 2.0, (c.min[1] + c.max[1]) / 2.0, (c.min[2] + c.max[2]) / 2.0};
      for (int a = 0; a < 3; ++a) half = std::max(half, std::abs(c.max[a] - c.min[a]) / 2.0);
      ++count;
    }
    if (!count) continue;
    Light l;
    l.at = sum * (kModelTexelMetres / count);
    l.colour = p.model->lightColour;
    if (half > 0) l.radius = half * kModelTexelMetres;
    l.reachFeet = *p.model->lightTiles * kBlockMetres / kMetresPerFoot;  // n tiles, in feet
    l.brightFeet = l.reachFeet / 2;
    l.tile = {p.block[0], p.block[1], p.block[2]};
    l.kind = p.name;
    out.push_back(l);
  }
  return out;
}

// A model's texture's mean (its opaque pixels, linear), RGB8 with the top byte 1: GI's albedo for its cubes.
static uint32_t meanAlbedo(const Model& m) {
  const auto lin = [](uint8_t v) {
    const double c = v / 255.0;
    return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
  };
  double sum[3] = {};
  size_t n = 0;
  for (size_t i = 0; i + 3 < m.rgba.size(); i += 4) {
    if (m.rgba[i + 3] < 128) continue;
    for (int c = 0; c < 3; ++c) sum[c] += lin(m.rgba[i + static_cast<size_t>(c)]);
    ++n;
  }
  if (!n) return 0;
  uint32_t w = 0x01000000u;
  for (int c = 0; c < 3; ++c) w |= static_cast<uint32_t>(std::clamp(std::lround(sum[c] / n * 255), 0L, 255L)) << (8 * c);
  return w;
}

// A species' leaves' mean albedo, as leaves.slang colours them (its ramp's
// four levels, darkened toward the crown's bottom by half of kGradient on the
// whole), linear RGB8 with the top byte 1; 0 without a ramp.
uint32_t leafAlbedo(int species) {
  const auto all = treeSpecies();
  if (species < 0 || static_cast<size_t>(species) >= all.size() || all[static_cast<size_t>(species)].ramp.empty()) return 0;
  const auto& ramp = all[static_cast<size_t>(species)].ramp;
  double sum[3] = {};
  for (size_t k = 0; k < 4; ++k) {
    const auto& c = ramp[std::min(ramp.size() - 1, k * (ramp.size() - 1) / 3)];
    for (int a = 0; a < 3; ++a) {
      const double v = c[static_cast<size_t>(a)] / 255.0;
      sum[a] += v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
    }
  }
  uint32_t w = 0x01000000u;
  for (int a = 0; a < 3; ++a) {
    w |= static_cast<uint32_t>(std::clamp(std::lround(sum[a] / 4 * (1 - 0.35 * 0.5) * 255), 0L, 255L)) << (8 * a);
  }
  return w;
}

std::vector<ModelBox> ModelPlacements::makeBoxes() const {
  std::vector<ModelBox> out;
  std::unordered_map<const Model*, uint32_t> albedos;
  for (const PlacedModel& p : placed) {
    const bool lamp = p.model->lightTiles.has_value();
    auto [it, fresh] = albedos.try_emplace(p.model, 0u);
    if (fresh) it->second = meanAlbedo(*p.model);
    for (const ModelCube& c : p.cubes) {
      // A light's cards (cubes flat along an axis: a torch's flames) let its light by.
      const bool card = c.min[0] == c.max[0] || c.min[1] == c.max[1] || c.min[2] == c.max[2];
      if (!c.light && !(lamp && card)) out.push_back({c.min, c.max, 0, it->second});
    }
    const int kHalf = kModelUnits / (2 * kGrid);  // half a Grid cell
    const uint32_t leaf = p.leafCells.empty() ? 0u : leafAlbedo(p.model->leafSpecies);
    for (const auto& c : p.leafCells) {
      out.push_back({{c[0] - kHalf, c[1] - kHalf, c[2] - kHalf}, {c[0] + kHalf, c[1] + kHalf, c[2] + kHalf}, kLeafPass, leaf});
    }
  }
  return out;
}

BlockLeaves blockLeaves(const World& world) {
  BlockLeaves out;
  const ChunkWorld& chunks = world.blocks();
  // The block types holding leaves, then the cells of the chunks that have any.
  std::unordered_set<int64_t> leaf, solid;
  const auto key = [](int x, int y, int z) {
    return (static_cast<int64_t>(x + (1 << 20)) << 42) | (static_cast<int64_t>(z + (1 << 20)) << 21) |
           static_cast<int64_t>(y + (1 << 20));
  };
  const ChunkShape& shape = chunks.shape();
  chunks.forEachChunk([&](int cx, int cz, std::span<const uint16_t> cells, std::span<const Block> palette) {
    std::vector<uint8_t> leafy(palette.size(), 0);
    bool any = false;
    for (size_t t = 1; t < palette.size(); ++t) {
      for (const Part& p : palette[t].view()) leafy[t] |= isLeavesMaterial(p.material) ? 1 : 0;
      any = any || leafy[t];
    }
    if (!any) return;
    for (size_t i = 0; i < cells.size(); ++i) {
      if (!leafy[cells[i]]) continue;
      const int lx = static_cast<int>(i % shape.size), lz = static_cast<int>(i / shape.size % shape.size);
      const int y = static_cast<int>(i / (shape.size * shape.size)) + shape.yMin;
      const int x = cx * shape.size + lx, z = cz * shape.size + lz;
      for (const Part& p : palette[cells[i]].view()) {
        if (!isLeavesMaterial(p.material)) continue;
        const GridCells c = partSolidCells(p);
        for (int b = 0; b < kGrid * kGrid * kGrid; ++b) {
          if (!c.test(static_cast<size_t>(b))) continue;
          const auto [gi, gj, gk] = atCell(b);
          leaf.insert(key(x * kGrid + gi, y * kGrid + gj, z * kGrid + gk));
        }
      }
    }
  });
  if (leaf.empty()) return out;
  out.cells = leaf.size();
  // A face against a block's opaque part is hidden, as one against a tree's wood.
  const auto inSolid = [&](const TreeCell& c) {
    const auto tile = [](int g) { return g >= 0 ? g / kGrid : -((-g + kGrid - 1) / kGrid); };
    const int tx = tile(c[0]), ty = tile(c[1]), tz = tile(c[2]);
    const Block* b = world.block(tx, ty, tz);
    if (!b) return false;
    const int at = cellAt(c[0] - tx * kGrid, c[1] - ty * kGrid, c[2] - tz * kGrid);
    for (const Part& p : b->view()) {
      if (isLeavesMaterial(p.material) || isGlassMaterial(p.material) || isSeeThroughMaterial(p.material)) continue;
      if (partSolidCells(p).test(static_cast<size_t>(at))) return true;
    }
    return false;
  };
  // Each clump (joined through faces) on its own: its height runs from its lowest cell to its highest.
  const auto unkey = [](int64_t k) {
    return TreeCell{static_cast<int>(k >> 42) - (1 << 20), static_cast<int>(k & ((1 << 21) - 1)) - (1 << 20),
                    static_cast<int>((k >> 21) & ((1 << 21) - 1)) - (1 << 20)};
  };
  std::vector<int64_t> order(leaf.begin(), leaf.end());
  std::sort(order.begin(), order.end());  // the same clumps in the same order every time
  std::unordered_set<int64_t> seen;
  static constexpr int kDirs[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  const int g = kModelUnits / kGrid;
  for (const int64_t start : order) {
    if (!seen.insert(start).second) continue;
    std::vector<TreeCell> clump{unkey(start)};
    for (size_t i = 0; i < clump.size(); ++i) {
      for (const auto& d : kDirs) {
        const TreeCell n{clump[i][0] + d[0], clump[i][1] + d[1], clump[i][2] + d[2]};
        const int64_t k = key(n[0], n[1], n[2]);
        if (leaf.contains(k) && seen.insert(k).second) clump.push_back(n);
      }
    }
    for (const ShownLeaf& l : leafShell(clump, inSolid)) {
      std::array<int, 3> centre{};
      for (int a = 0; a < 3; ++a) centre[a] = l.at[a] * g + g / 2 - kModelUnits / 2;
      out.shown.push_back({centre, l.faces, static_cast<float>(l.height)});
    }
  }
  return out;
}

}  // namespace bxbe
