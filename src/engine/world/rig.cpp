#include "engine/world/rig.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <fstream>
#include <iterator>
#include <unordered_map>

#include "engine/json.h"
#include "engine/world/model.h"

namespace bxbe {
namespace {

constexpr double kEps = 1e-6;
constexpr double kDeg = 3.14159265358979323846 / 180;

// Blockbench's face names to kFaceDirs' order.
constexpr std::pair<const char*, int> kFaceNames[6] = {{"east", 0}, {"west", 1}, {"up", 2},
                                                       {"down", 3}, {"south", 4}, {"north", 5}};

double num(const JsonValue* v, double fallback) { return v && v->isNumber() ? v->asNumber() : fallback; }

Vec3 vec3(const JsonValue* v, const Vec3& fallback = {}) {
  if (!v || !v->isArray() || v->asArray().size() < 3) return fallback;
  const auto& a = v->asArray();
  return {num(&a[0], fallback.x), num(&a[1], fallback.y), num(&a[2], fallback.z)};
}

std::string str(const JsonValue* v) { return v && v->isString() ? v->asString() : ""; }

// A keyframe's number: Blockbench writes them as strings (Molang allowed).
// What isn't a plain number is fallback, and *molang is set.
double keyNumber(const JsonValue* v, double fallback, bool* molang) {
  if (!v) return fallback;
  if (v->isNumber()) return v->asNumber();
  if (!v->isString()) return fallback;
  std::string_view s = v->asString();
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
  if (s.empty()) return fallback;
  if (s.front() == '+') s.remove_prefix(1);
  double out = 0;
  const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
  if (ec != std::errc() || end != s.data() + s.size()) {
    *molang = true;
    return fallback;
  }
  return out;
}

Mat4 translation(const Vec3& t) {
  Mat4 m = Mat4::identity();
  m.m[0][3] = static_cast<float>(t.x);
  m.m[1][3] = static_cast<float>(t.y);
  m.m[2][3] = static_cast<float>(t.z);
  return m;
}

// Turned x, then y, then z (degrees): Rz Ry Rx.
Mat4 rotation(const Vec3& deg) {
  const double cx = std::cos(deg.x * kDeg), sx = std::sin(deg.x * kDeg);
  const double cy = std::cos(deg.y * kDeg), sy = std::sin(deg.y * kDeg);
  const double cz = std::cos(deg.z * kDeg), sz = std::sin(deg.z * kDeg);
  const double r[3][3] = {{cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx},
                          {sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx},
                          {-sy, cy * sx, cy * cx}};
  Mat4 m = Mat4::identity();
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) m.m[i][j] = static_cast<float>(r[i][j]);
  }
  return m;
}

Mat4 scaling(const Vec3& s) {
  Mat4 m = Mat4::identity();
  m.m[0][0] = static_cast<float>(s.x);
  m.m[1][1] = static_cast<float>(s.y);
  m.m[2][2] = static_cast<float>(s.z);
  return m;
}

double axis(const Vec3& v, int a) { return a == 0 ? v.x : a == 1 ? v.y : v.z; }
void setAxis(Vec3& v, int a, double x) { (a == 0 ? v.x : a == 1 ? v.y : v.z) = x; }

double catmullRom(double p0, double p1, double p2, double p3, double t) {
  const double t2 = t * t, t3 = t2 * t;
  return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (3 * p1 - p0 - 3 * p2 + p3) * t3);
}

// A cubic bezier through (x0, y0) .. (x3, y3), read at x (between x0 and x3):
// its parameter found by bisection (x runs one way when the handles stay
// inside the span, as Blockbench keeps them).
double bezierAt(double x0, double y0, double x1, double y1, double x2, double y2, double x3, double y3, double x) {
  const auto at = [](double a, double b, double c, double d, double s) {
    const double u = 1 - s;
    return u * u * u * a + 3 * u * u * s * b + 3 * u * s * s * c + s * s * s * d;
  };
  double lo = 0, hi = 1;
  for (int i = 0; i < 40; ++i) {
    const double mid = (lo + hi) / 2;
    (at(x0, x1, x2, x3, mid) < x ? lo : hi) = mid;
  }
  return at(y0, y1, y2, y3, (lo + hi) / 2);
}

}  // namespace

int Rig::bone(std::string_view n) const {
  for (size_t i = 0; i < bones.size(); ++i) {
    if (bones[i].name == n) return static_cast<int>(i);
  }
  return -1;
}

const RigAnimation* Rig::animation(std::string_view n) const {
  for (const RigAnimation& a : animations) {
    if (a.name == n) return &a;
  }
  return nullptr;
}

std::optional<Rig> parseRig(std::string_view text, const std::string& name, const std::filesystem::path& dir,
                            std::string* error) {
  const std::optional<JsonValue> parsed = parseJson(text);
  if (!parsed || !parsed->isObject()) {
    if (error) *error = "not a .bbmodel (no JSON object)";
    return std::nullopt;
  }
  const JsonValue& json = *parsed;
  Rig rig;
  rig.name = name;
  const auto warn = [&](std::string s) { rig.warnings.push_back(std::move(s)); };

  BBTextures tex = readBBTextures(json, dir, rig.warnings);
  rig.rgba = std::move(tex.rgba);
  rig.normals = std::move(tex.normals);
  rig.specular = std::move(tex.specular);
  rig.width = tex.width;
  rig.height = tex.height;
  const JsonValue* res = json.get("resolution");
  const double uvw = num(tex.albedo ? tex.albedo->get("uv_width") : nullptr, num(res ? res->get("width") : nullptr, rig.width));
  const double uvh = num(tex.albedo ? tex.albedo->get("uv_height") : nullptr, num(res ? res->get("height") : nullptr, rig.height));
  const double su = uvw > 0 ? rig.width / uvw : 1;
  double sv = uvh > 0 ? rig.height / uvh : 1;
  rig.pixelsPerUnit = su;
  // An animated texture (world/model.cpp's): frames of the uv's height stacked
  // down it. The uv maps the first; RigDraw::frame picks one.
  if (const double frameH = uvh * su, frames = frameH >= 1 ? rig.height / frameH : 0;
      frames >= 2 && std::abs(frames - std::round(frames)) < 1e-6) {
    rig.frames = static_cast<int>(std::lround(frames));
    rig.frameHeight = static_cast<int>(std::lround(frameH));
    const double fps = num(tex.albedo ? tex.albedo->get("fps") : nullptr, 7);
    const double frameTime = num(tex.albedo ? tex.albedo->get("frame_time") : nullptr, 1);
    rig.frameSeconds = fps > 0 ? std::max(frameTime, 1.0) / fps : 0.25;
    sv = su;
  }
  if (std::abs(su - sv) > 1e-3) {
    warn(std::format("its texture is {} x {} pixels a uv unit, not square (animated textures aren't read on a rig): "
                     "drawn at {} both ways", su, sv, su));
  }

  // Groups by uuid (format 5's "groups"; older files keep them in the outliner).
  std::unordered_map<std::string, const JsonValue*> groups, elements;
  if (const JsonValue* g = json.get("groups"); g && g->isArray()) {
    for (const JsonValue& v : g->asArray()) groups[str(v.get("uuid"))] = &v;
  }
  if (const JsonValue* e = json.get("elements"); e && e->isArray()) {
    for (const JsonValue& v : e->asArray()) elements[str(v.get("uuid"))] = &v;
  }
  std::unordered_map<std::string, int> boneOfUuid;
  std::unordered_map<std::string, bool> placed;  // elements met in the outliner

  const auto addElement = [&](const JsonValue& el, int bone) {
    const std::string elName = str(el.get("name"));
    const std::string label = "\"" + elName + "\"";
    if (const JsonValue* ex = el.get("export"); ex && ex->isBool() && !ex->asBool()) return;
    const std::string type = el.get("type") && el.get("type")->isString() ? el.get("type")->asString() : "cube";
    if (type == "locator" || type == "null_object") {
      rig.points.push_back({elName, bone, vec3(el.get("position"), vec3(el.get("from")))});
      return;
    }
    if (type != "cube") {
      warn(std::format("{}: {} elements aren't read on a rig: skipped", label, type));
      return;
    }
    RigCube c;
    c.name = elName;
    c.bone = bone;
    c.from = vec3(el.get("from"));
    c.to = vec3(el.get("to"));
    for (int a = 0; a < 3; ++a) {
      if (axis(c.from, a) > axis(c.to, a)) {
        const double t = axis(c.from, a);
        setAxis(c.from, a, axis(c.to, a));
        setAxis(c.to, a, t);
      }
    }
    const double inflate = num(el.get("inflate"), 0);
    c.from = c.from - Vec3{inflate, inflate, inflate};
    c.to = c.to + Vec3{inflate, inflate, inflate};
    c.origin = vec3(el.get("origin"));
    c.rotation = vec3(el.get("rotation"));
    const JsonValue* faces = el.get("faces");
    for (const auto& [faceName, dir] : kFaceNames) {
      const JsonValue* f = faces ? faces->get(faceName) : nullptr;
      if (!f) continue;
      const JsonValue* t = f->get("texture");
      const JsonValue* uv = f->get("uv");
      if (!t || t->isNull() || (t->isBool() && !t->asBool())) continue;
      if (!uv || !uv->isArray() || uv->asArray().size() < 4) {
        warn(std::format("{} {}: no uv: not drawn", label, faceName));
        continue;
      }
      if (tex.albedoIndex >= 0 && t->isNumber() && static_cast<int>(t->asNumber()) != tex.albedoIndex) {
        warn(std::format("{} {}: uses a second texture: drawn from the first", label, faceName));
      }
      const auto& a = uv->asArray();
      RigFace face;
      face.uv = {static_cast<float>(num(&a[0], 0) * su), static_cast<float>(num(&a[1], 0) * sv),
                 static_cast<float>(num(&a[2], 0) * su), static_cast<float>(num(&a[3], 0) * sv)};
      const double r = num(f->get("rotation"), 0);
      if (std::fmod(r, 90) != 0) warn(std::format("{} {}: uv rotation {}: drawn at the nearest quarter", label, faceName, r));
      face.turns = ((static_cast<int>(std::lround(r / 90)) % 4) + 4) % 4;
      c.faces[dir] = face;
    }
    rig.cubes.push_back(std::move(c));
  };

  // The outliner, depth first: a group is a bone, a string an element on the bone it's in.
  const auto walk = [&](auto& self, const JsonValue& node, int bone) -> void {
    if (node.isString()) {
      const auto it = elements.find(node.asString());
      if (it == elements.end()) return;
      placed[node.asString()] = true;
      addElement(*it->second, bone);
      return;
    }
    if (!node.isObject()) return;
    const std::string uuid = str(node.get("uuid"));
    const auto g = groups.find(uuid);
    const JsonValue& group = g != groups.end() ? *g->second : node;
    RigBone b;
    b.name = str(group.get("name"));
    b.parent = bone;
    b.pivot = vec3(group.get("origin"));
    b.rotation = vec3(group.get("rotation"));
    for (const RigBone& o : rig.bones) {
      if (o.name == b.name) warn(std::format("two bones are named \"{}\": animations and code find the first", b.name));
    }
    const int index = static_cast<int>(rig.bones.size());
    rig.bones.push_back(std::move(b));
    boneOfUuid[uuid] = index;
    if (const JsonValue* ch = node.get("children"); ch && ch->isArray()) {
      for (const JsonValue& c : ch->asArray()) self(self, c, index);
    }
  };
  if (const JsonValue* o = json.get("outliner"); o && o->isArray()) {
    for (const JsonValue& n : o->asArray()) walk(walk, n, -1);
  }
  if (const JsonValue* e = json.get("elements"); e && e->isArray()) {
    for (const JsonValue& v : e->asArray()) {
      if (!placed.contains(str(v.get("uuid")))) addElement(v, -1);
    }
  }

  // Animations: each animator a bone's keyframes, found by its group's uuid, else its name.
  if (const JsonValue* anims = json.get("animations"); anims && anims->isArray()) {
    for (const JsonValue& av : anims->asArray()) {
      RigAnimation anim;
      anim.name = str(av.get("name"));
      const std::string loop = str(av.get("loop"));
      anim.loop = loop == "loop" ? RigLoop::Loop : loop == "hold" ? RigLoop::Hold : RigLoop::Once;
      anim.length = num(av.get("length"), 0);
      bool molang = false;
      double lastKey = 0;
      const JsonValue* animators = av.get("animators");
      for (const auto& [uuid, an] : animators && animators->isObject() ? animators->asObject() : JsonValue::Object{}) {
        const std::string type = str(an.get("type"));
        if (!type.empty() && type != "bone") continue;  // effects: sounds, particles
        int bone = -1;
        if (const auto it = boneOfUuid.find(uuid); it != boneOfUuid.end()) bone = it->second;
        if (bone < 0) bone = rig.bone(str(an.get("name")));
        const JsonValue* kfs = an.get("keyframes");
        if (!kfs || !kfs->isArray() || kfs->asArray().empty()) continue;
        if (bone < 0) {
          warn(std::format("animation \"{}\": no bone \"{}\": its keys skipped", anim.name, str(an.get("name"))));
          continue;
        }
        RigTrack track;
        track.bone = bone;
        for (const JsonValue& k : kfs->asArray()) {
          const std::string ch = str(k.get("channel"));
          const int channel = ch == "rotation" ? 0 : ch == "position" ? 1 : ch == "scale" ? 2 : -1;
          if (channel < 0) continue;
          const double fallback = channel == 2 ? 1 : 0;
          const auto point = [&](const JsonValue& p) {
            return Vec3{keyNumber(p.get("x"), fallback, &molang), keyNumber(p.get("y"), fallback, &molang),
                        keyNumber(p.get("z"), fallback, &molang)};
          };
          const JsonValue* dps = k.get("data_points");
          if (!dps || !dps->isArray() || dps->asArray().empty()) continue;
          RigKey key;
          key.time = num(k.get("time"), 0);
          key.pre = point(dps->asArray()[0]);
          key.post = dps->asArray().size() > 1 ? point(dps->asArray()[1]) : key.pre;
          const std::string ease = str(k.get("interpolation"));
          key.ease = ease == "catmullrom" ? RigEase::Smooth
                     : ease == "step"     ? RigEase::Step
                     : ease == "bezier"   ? RigEase::Bezier
                                          : RigEase::Linear;
          key.leftTime = vec3(k.get("bezier_left_time"), key.leftTime);
          key.leftValue = vec3(k.get("bezier_left_value"), key.leftValue);
          key.rightTime = vec3(k.get("bezier_right_time"), key.rightTime);
          key.rightValue = vec3(k.get("bezier_right_value"), key.rightValue);
          lastKey = std::max(lastKey, key.time);
          track.keys[channel].push_back(key);
        }
        for (auto& ks : track.keys) {
          std::stable_sort(ks.begin(), ks.end(), [](const RigKey& a, const RigKey& b) { return a.time < b.time; });
        }
        anim.tracks.push_back(std::move(track));
      }
      if (molang) warn(std::format("animation \"{}\": keys with Molang (not a plain number) are read as rest", anim.name));
      if (anim.length <= 0) anim.length = lastKey;
      rig.animations.push_back(std::move(anim));
    }
  }
  return rig;
}

std::optional<Rig> loadRig(const std::filesystem::path& file, const std::string& name, std::string* error) {
  std::ifstream in(file, std::ios::binary);
  if (!in) {
    if (error) *error = "can't be opened";
    return std::nullopt;
  }
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  return parseRig(text, name, file.parent_path(), error);
}

RigPose restPose(const Rig& rig) { return RigPose(rig.bones.size()); }

std::optional<Vec3> sampleKeys(const std::vector<RigKey>& keys, double t) {
  if (keys.empty()) return std::nullopt;
  if (t <= keys.front().time) return keys.front().pre;
  if (t >= keys.back().time) return keys.back().post;
  size_t i = 0;
  while (i + 1 < keys.size() && keys[i + 1].time <= t) ++i;
  const RigKey& a = keys[i];
  const RigKey& b = keys[i + 1];
  const double span = b.time - a.time;
  if (span <= kEps) return b.post;
  const double s = (t - a.time) / span;
  if (a.ease == RigEase::Step) return a.post;
  Vec3 out;
  if (a.ease == RigEase::Smooth || b.ease == RigEase::Smooth) {
    const Vec3 p0 = i > 0 ? keys[i - 1].post : a.post;
    const Vec3 p3 = i + 2 < keys.size() ? keys[i + 2].pre : b.pre;
    for (int x = 0; x < 3; ++x) {
      setAxis(out, x, catmullRom(axis(p0, x), axis(a.post, x), axis(b.pre, x), axis(p3, x), s));
    }
    return out;
  }
  if (a.ease == RigEase::Bezier || b.ease == RigEase::Bezier) {
    // A key that isn't bezier holds its handle on itself.
    const bool ab = a.ease == RigEase::Bezier, bb = b.ease == RigEase::Bezier;
    for (int x = 0; x < 3; ++x) {
      const double y0 = axis(a.post, x), y3 = axis(b.pre, x);
      const double x1 = a.time + (ab ? std::clamp(axis(a.rightTime, x), 0.0, span) : 0);
      const double y1 = y0 + (ab ? axis(a.rightValue, x) : 0);
      const double x2 = b.time + (bb ? std::clamp(axis(b.leftTime, x), -span, 0.0) : 0);
      const double y2 = y3 + (bb ? axis(b.leftValue, x) : 0);
      setAxis(out, x, bezierAt(a.time, y0, x1, y1, x2, y2, b.time, y3, t));
    }
    return out;
  }
  return a.post + (b.pre - a.post) * s;
}

std::optional<double> animationTime(const RigAnimation& anim, double t) {
  t = std::max(t, 0.0);
  const double len = anim.length;
  switch (anim.loop) {
    case RigLoop::Loop:
      return len > kEps ? std::fmod(t, len) : 0.0;
    case RigLoop::Hold:
      return std::min(t, len);
    case RigLoop::Once:
      break;
  }
  if (t > len) return std::nullopt;
  return t;
}

void applyAnimation(const Rig& rig, const RigAnimation& anim, double t, double weight, RigPose& pose) {
  const std::optional<double> at = animationTime(anim, t);
  if (!at) return;
  pose.resize(rig.bones.size());
  for (const RigTrack& track : anim.tracks) {
    if (track.bone < 0 || track.bone >= static_cast<int>(pose.size())) continue;
    BonePose& p = pose[track.bone];
    // The keys turn as the groups do (rig.h): into the pose's handedness.
    if (const auto r = sampleKeys(track.keys[0], *at)) p.rotation += Vec3{-r->x, -r->y, r->z} * weight;
    if (const auto q = sampleKeys(track.keys[1], *at)) p.position += *q * weight;
    if (const auto s = sampleKeys(track.keys[2], *at)) {
      p.scale = {p.scale.x * (1 + (s->x - 1) * weight), p.scale.y * (1 + (s->y - 1) * weight),
                 p.scale.z * (1 + (s->z - 1) * weight)};
    }
  }
}

std::vector<Mat4> boneMatrices(const Rig& rig, const RigPose& pose) {
  std::vector<Mat4> out(rig.bones.size(), Mat4::identity());
  for (size_t i = 0; i < rig.bones.size(); ++i) {
    const RigBone& b = rig.bones[i];
    const BonePose p = i < pose.size() ? pose[i] : BonePose{};
    const Vec3 parentPivot = b.parent >= 0 ? rig.bones[b.parent].pivot : Vec3{};
    // Blockbench's animator: rotation x and y negated, position x negated.
    const Vec3 turn = b.rotation + Vec3{-p.rotation.x, -p.rotation.y, p.rotation.z};
    const Vec3 move = b.pivot - parentPivot + Vec3{-p.position.x, p.position.y, p.position.z};
    const Mat4 local = translation(move) * rotation(turn) * scaling(p.scale);
    out[i] = b.parent >= 0 ? out[b.parent] * local : local;
  }
  return out;
}

Mat4 cubeMatrix(const Rig& rig, const RigCube& cube, const std::vector<Mat4>& bones) {
  const Mat4 own = translation(cube.origin) * rotation(cube.rotation) * translation(cube.origin * -1);
  if (cube.bone < 0 || cube.bone >= static_cast<int>(bones.size())) return own;
  return bones[cube.bone] * translation(rig.bones[cube.bone].pivot * -1) * own;
}

namespace {

using M3 = std::array<std::array<double, 3>, 3>;

M3 rotation3(const Vec3& deg) {
  const Mat4 m = rotation(deg);
  M3 r{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) r[i][j] = m.m[i][j];
  }
  return r;
}

M3 mul(const M3& a, const M3& b) {
  M3 r{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
  }
  return r;
}

// Rodrigues: `rad` round the unit axis a.
M3 axisAngle(const Vec3& a, double rad) {
  const double c = std::cos(rad), s = std::sin(rad), t = 1 - c;
  return {{{t * a.x * a.x + c, t * a.x * a.y - s * a.z, t * a.x * a.z + s * a.y},
           {t * a.x * a.y + s * a.z, t * a.y * a.y + c, t * a.y * a.z - s * a.x},
           {t * a.x * a.z - s * a.y, t * a.y * a.z + s * a.x, t * a.z * a.z + c}}};
}

// rotation()'s angles back from its matrix (Rz Ry Rx), degrees.
Vec3 eulerOf(const M3& r) {
  const double sy = std::clamp(-r[2][0], -1.0, 1.0);
  const double y = std::asin(sy);
  if (std::abs(sy) > 0.99999) return {0, y / kDeg, std::atan2(-r[0][1], r[1][1]) / kDeg};  // gimbal: x into z
  return {std::atan2(r[2][1], r[2][2]) / kDeg, y / kDeg, std::atan2(r[1][0], r[0][0]) / kDeg};
}

Vec3 crossOf(const Vec3& a, const Vec3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double dotOf(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double lengthOf(const Vec3& a) { return std::sqrt(dotOf(a, a)); }

}  // namespace

void turnBone(const Rig& rig, RigPose& pose, int bone, const Vec3& axis, double degrees) {
  const double len = lengthOf(axis);
  if (bone < 0 || bone >= static_cast<int>(rig.bones.size()) || len < 1e-12 || degrees == 0) return;
  if (pose.size() < rig.bones.size()) pose.resize(rig.bones.size());
  const RigBone& b = rig.bones[bone];
  // The axis in the parent's frame: its turn's transpose (columns unscaled).
  Vec3 a = axis * (1 / len);
  if (b.parent >= 0) {
    const Mat4 p = boneMatrices(rig, pose)[b.parent];
    Vec3 local;
    for (int c = 0; c < 3; ++c) {
      const Vec3 col{p.m[0][c], p.m[1][c], p.m[2][c]};
      const double cl = lengthOf(col);
      (c == 0 ? local.x : c == 1 ? local.y : local.z) = cl > 1e-12 ? dotOf(col, a) / cl : 0;
    }
    const double ll = lengthOf(local);
    if (ll < 1e-12) return;
    a = local * (1 / ll);
  }
  BonePose& p = pose[bone];
  const Vec3 now = b.rotation + Vec3{-p.rotation.x, -p.rotation.y, p.rotation.z};
  const Vec3 turned = eulerOf(mul(axisAngle(a, degrees * kDeg), rotation3(now))) - b.rotation;
  p.rotation = {-turned.x, -turned.y, turned.z};
}

void aimBone(const Rig& rig, RigPose& pose, int bone, const Vec3& through, const Vec3& target) {
  if (bone < 0 || bone >= static_cast<int>(rig.bones.size())) return;
  const std::vector<Mat4> bones = boneMatrices(rig, pose);
  const Vec3 joint = posedPoint(rig, bone, rig.bones[bone].pivot, bones);
  const Vec3 c = posedPoint(rig, bone, through, bones) - joint, t = target - joint;
  const Vec3 axis = crossOf(c, t);
  const double angle = std::atan2(lengthOf(axis), dotOf(c, t));
  if (lengthOf(c) < 1e-9 || lengthOf(t) < 1e-9 || angle < 1e-9) return;
  if (lengthOf(axis) < 1e-12) return;  // pointing straight away: no least way (left as it is)
  turnBone(rig, pose, bone, axis, angle / kDeg);
}

Vec3 posedPoint(const Rig& rig, int bone, const Vec3& at, const std::vector<Mat4>& bones) {
  if (bone < 0 || bone >= static_cast<int>(bones.size())) return at;
  const Vec3 v = at - rig.bones[bone].pivot;
  const auto r = bones[bone].apply(v.x, v.y, v.z);
  return {r[0], r[1], r[2]};
}

}  // namespace bxbe
