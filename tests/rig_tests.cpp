// --- Rigs: jointed .bbmodel characters read, keyed and posed ---
#include <doctest/doctest.h>

#include <cmath>
#include <filesystem>
#include <numbers>
#include <fstream>
#include <string>

#include "engine/render/rigs.h"
#include "engine/render/textures.h"
#include "engine/world/model.h"
#include "engine/world/rig.h"
#include "engine/world/scale.h"

using namespace bxbe;

namespace {

std::filesystem::path scratch(const char* name) {
  const auto dir = std::filesystem::temp_directory_path() / "bxbe_rig_tests" / name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

// A torso (pivot at the hips) with a chest, an arm on the chest and a forearm
// on the arm; a hand locator; a cube outside every group. Format 5: groups by
// uuid, the outliner holding uuids. Texture 32 x 32 over a 16 x 16 uv space: 2
// pixels a unit.
const char* kRig = R"json({
  "meta": {"format_version": "5.0", "model_format": "free"},
  "resolution": {"width": 16, "height": 16},
  "elements": [
    {"uuid": "c-torso", "name": "Belly", "type": "cube", "from": [-4, 11, -2], "to": [4, 16, 2], "origin": [0, 0, 0],
     "inflate": 0.5,
     "faces": {"north": {"uv": [0, 0, 8, 5], "texture": 0}, "south": {"uv": [8, 0, 0, 5], "texture": 0, "rotation": 180},
               "up": {"uv": [0, 0, 1, 1], "texture": null}}},
    {"uuid": "c-arm", "name": "UpperArm", "type": "cube", "from": [4, 10, -1], "to": [6, 20, 1], "origin": [0, 0, 0],
     "faces": {"east": {"uv": [0, 6, 2, 16], "texture": 0}}},
    {"uuid": "c-fore", "name": "Forearm", "type": "cube", "from": [4, 2, -1], "to": [6, 10, 1], "origin": [5, 10, 0],
     "rotation": [0, 0, 90], "faces": {}},
    {"uuid": "l-grip", "name": "grip", "type": "locator", "position": [5, 2, 0]},
    {"uuid": "c-loose", "name": "Loose", "type": "cube", "from": [0, 0, 0], "to": [1, 1, 1], "faces": {}}
  ],
  "groups": [
    {"uuid": "g-torso", "name": "Torso", "origin": [0, 11, 0], "rotation": [0, 0, 0]},
    {"uuid": "g-chest", "name": "Chest", "origin": [0, 15, 0], "rotation": [0, 0, 0]},
    {"uuid": "g-arm", "name": "Arm", "origin": [4, 20, 0], "rotation": [0, 0, 0]},
    {"uuid": "g-fore", "name": "Forearm", "origin": [5, 10, 0], "rotation": [0, 0, 0]}
  ],
  "outliner": [
    {"uuid": "g-torso", "children": ["c-torso",
      {"uuid": "g-chest", "children": [
        {"uuid": "g-arm", "children": ["c-arm", {"uuid": "g-fore", "children": ["c-fore", "l-grip"]}]}]}]}
  ],
  "textures": [{"name": "body.png", "relative_path": "body.png", "width": 32, "height": 32, "uv_width": 16, "uv_height": 16}],
  "animations": [
    {"uuid": "a1", "name": "raise", "loop": "hold", "length": 1,
     "animators": {
       "g-arm": {"name": "Arm", "type": "bone", "keyframes": [
         {"channel": "rotation", "time": 0, "interpolation": "linear", "data_points": [{"x": "0", "y": "0", "z": "0"}]},
         {"channel": "rotation", "time": 1, "interpolation": "linear", "data_points": [{"x": "0", "y": "0", "z": "90"}]}]},
       "effects": {"name": "Effects", "type": "effect", "keyframes": []}}},
    {"uuid": "a2", "name": "nod", "loop": "loop", "length": 0,
     "animators": {
       "g-chest": {"name": "Chest", "type": "bone", "keyframes": [
         {"channel": "rotation", "time": 0.5, "data_points": [{"x": "math.sin(q.anim_time)", "y": 0, "z": 0}]}]},
       "nobody": {"name": "Missing", "type": "bone", "keyframes": [
         {"channel": "position", "time": 0, "data_points": [{"x": 1, "y": 0, "z": 0}]}]}}}
  ]
})json";

Rig readRig(const char* name, const char* text) {
  const auto dir = scratch(name);
  std::vector<uint8_t> rgba(32 * 32 * 4, 255);
  REQUIRE(writePng(dir / "body.png", rgba.data(), 32, 32));
  std::ofstream(dir / "rig.bbmodel") << text;
  std::string error;
  const std::optional<Rig> rig = loadRig(dir / "rig.bbmodel", "body", &error);
  REQUIRE_MESSAGE(rig, error);
  return *rig;
}

const RigCube& cubeNamed(const Rig& r, const std::string& name) {
  for (const RigCube& c : r.cubes) {
    if (c.name == name) return c;
  }
  FAIL("no cube " << name);
  return r.cubes[0];
}

bool warned(const Rig& r, const std::string& what) {
  for (const auto& w : r.warnings) {
    if (w.find(what) != std::string::npos) return true;
  }
  return false;
}

void checkNear(const Vec3& a, const Vec3& b) {
  CHECK(a.x == doctest::Approx(b.x).epsilon(1e-4));
  CHECK(a.y == doctest::Approx(b.y).epsilon(1e-4));
  CHECK(a.z == doctest::Approx(b.z).epsilon(1e-4));
}

Vec3 apply(const Mat4& m, const Vec3& v) {
  const auto r = m.apply(v.x, v.y, v.z);
  return {r[0], r[1], r[2]};
}

RigKey key(double t, double v, RigEase ease = RigEase::Linear) {
  RigKey k;
  k.time = t;
  k.pre = k.post = {v, v, v};
  k.ease = ease;
  return k;
}

}  // namespace

TEST_CASE("a rig is read: bones from groups, cubes and points on them, uv at the texture's pixels") {
  const Rig rig = readRig("read", kRig);
  REQUIRE(rig.bones.size() == 4);
  CHECK(rig.bones[0].name == "Torso");
  CHECK(rig.bones[0].parent == -1);
  CHECK(rig.bone("Chest") == 1);
  CHECK(rig.bones[rig.bone("Arm")].parent == rig.bone("Chest"));
  CHECK(rig.bones[rig.bone("Forearm")].parent == rig.bone("Arm"));
  CHECK(rig.bone("Nobody") == -1);
  CHECK(rig.pixelsPerUnit == doctest::Approx(2));

  const RigCube& belly = cubeNamed(rig, "Belly");
  CHECK(belly.bone == rig.bone("Torso"));
  checkNear(belly.from, {-4.5, 10.5, -2.5});  // inflate 0.5
  checkNear(belly.to, {4.5, 16.5, 2.5});
  REQUIRE(belly.faces[5]);  // north
  CHECK(belly.faces[5]->uv == std::array<float, 4>{0, 0, 16, 10});
  REQUIRE(belly.faces[4]);
  CHECK(belly.faces[4]->turns == 2);
  CHECK_FALSE(belly.faces[2]);  // texture null: not drawn
  CHECK(cubeNamed(rig, "Forearm").bone == rig.bone("Forearm"));
  CHECK(cubeNamed(rig, "Loose").bone == -1);
  REQUIRE(rig.points.size() == 1);
  CHECK(rig.points[0].name == "grip");
  CHECK(rig.points[0].bone == rig.bone("Forearm"));

  REQUIRE(rig.animations.size() == 2);
  const RigAnimation* raise = rig.animation("raise");
  REQUIRE(raise);
  CHECK(raise->loop == RigLoop::Hold);
  REQUIRE(raise->tracks.size() == 1);  // the effects animator passed over
  CHECK(raise->tracks[0].keys[0].size() == 2);
  const RigAnimation* nod = rig.animation("nod");
  REQUIRE(nod);
  CHECK(nod->length == doctest::Approx(0.5));  // 0 in the file: its last key
  CHECK(warned(rig, "Molang"));
  CHECK(warned(rig, "Missing"));
}

TEST_CASE("a rig poses: bones turn about their pivots and carry their children") {
  const Rig rig = readRig("pose", kRig);
  const int arm = rig.bone("Arm"), fore = rig.bone("Forearm");

  // At rest every cube is where the file has it, its own turn included: the
  // forearm cube turned a quarter about z through (5, 10, 0).
  {
    const auto bones = boneMatrices(rig, restPose(rig));
    checkNear(apply(cubeMatrix(rig, cubeNamed(rig, "UpperArm"), bones), {5, 10, 0}), {5, 10, 0});
    checkNear(apply(cubeMatrix(rig, cubeNamed(rig, "Forearm"), bones), {5, 2, 0}), {13, 10, 0});
    checkNear(posedPoint(rig, fore, rig.points[0].at, bones), {5, 2, 0});
  }

  // The arm turned 90 about z (z is as Blockbench shows it): its elbow (5, 10)
  // swings about the shoulder (4, 20) to (14, 21); the forearm and its grip go with it.
  RigPose pose = restPose(rig);
  pose[arm].rotation = {0, 0, 90};
  auto bones = boneMatrices(rig, pose);
  checkNear(posedPoint(rig, arm, {5, 10, 0}, bones), {14, 21, 0});
  checkNear(posedPoint(rig, fore, {5, 10, 0}, bones), {14, 21, 0});
  checkNear(posedPoint(rig, fore, rig.points[0].at, bones), {22, 21, 0});

  // Blockbench's animator negates x and y: an x of 90 turns the arm by -90,
  // taking the hanging elbow to +z.
  pose = restPose(rig);
  pose[arm].rotation = {90, 0, 0};
  bones = boneMatrices(rig, pose);
  checkNear(posedPoint(rig, arm, {4, 10, 0}, bones), {4, 20, 10});
  // And position's x: +2 moves the bone to -x.
  pose = restPose(rig);
  pose[arm].position = {2, 1, 0};
  bones = boneMatrices(rig, pose);
  checkNear(posedPoint(rig, arm, {4, 10, 0}, bones), {2, 11, 0});

  // The animation: the arm half raised at 0.5 s, all the way from 1 s (hold).
  pose = restPose(rig);
  applyAnimation(rig, *rig.animation("raise"), 0.5, 1, pose);
  CHECK(pose[arm].rotation.z == doctest::Approx(45));
  pose = restPose(rig);
  applyAnimation(rig, *rig.animation("raise"), 3, 0.5, pose);
  CHECK(pose[arm].rotation.z == doctest::Approx(45));  // held at 90, half weight
}

TEST_CASE("a group's own rotation is its rest pose; the animation adds to it") {
  std::string text = kRig;
  const std::string from = R"("name": "Arm", "origin": [4, 20, 0], "rotation": [0, 0, 0])";
  text.replace(text.find(from), from.size(), R"("name": "Arm", "origin": [4, 20, 0], "rotation": [0, 0, 90])");
  const Rig rig = readRig("rest", text.c_str());
  const int arm = rig.bone("Arm");
  RigPose pose = restPose(rig);
  checkNear(posedPoint(rig, arm, {5, 10, 0}, boneMatrices(rig, pose)), {14, 21, 0});
  pose[arm].rotation = {0, 0, -90};
  checkNear(posedPoint(rig, arm, {5, 10, 0}, boneMatrices(rig, pose)), {5, 10, 0});
}

TEST_CASE("an older rig keeps its groups in the outliner") {
  const char* text = R"({
    "meta": {"format_version": "4.5", "model_format": "free"},
    "resolution": {"width": 16, "height": 16},
    "elements": [{"uuid": "c1", "name": "Leg", "from": [0, 0, 0], "to": [2, 6, 2], "faces": {}}],
    "outliner": [{"uuid": "g1", "name": "Leg_L", "origin": [1, 6, 1], "rotation": [10, 0, 0], "children": ["c1"]}],
    "textures": [{"name": "body.png", "relative_path": "body.png", "width": 32, "height": 32}]
  })";
  const Rig rig = readRig("old", text);
  REQUIRE(rig.bones.size() == 1);
  CHECK(rig.bones[0].name == "Leg_L");
  checkNear(rig.bones[0].pivot, {1, 6, 1});
  checkNear(rig.bones[0].rotation, {10, 0, 0});
  CHECK(rig.cubes[0].bone == 0);
}

TEST_CASE("keys ease: linear, step, split, smooth and bezier") {
  // Before the first key, its value; after the last, the last's.
  std::vector<RigKey> keys{key(0, 0), key(1, 10)};
  CHECK(sampleKeys(keys, -1)->x == doctest::Approx(0));
  CHECK(sampleKeys(keys, 0.25)->x == doctest::Approx(2.5));
  CHECK(sampleKeys(keys, 5)->x == doctest::Approx(10));
  CHECK_FALSE(sampleKeys({}, 0));

  keys = {key(0, 0, RigEase::Step), key(1, 10)};
  CHECK(sampleKeys(keys, 0.99)->x == doctest::Approx(0));

  // A split key jumps: arriving at its first value, leaving from its second.
  RigKey split = key(1, 10);
  split.post = {-10, -10, -10};
  keys = {key(0, 0), split, key(2, 0)};
  CHECK(sampleKeys(keys, 0.5)->x == doctest::Approx(5));
  CHECK(sampleKeys(keys, 1.5)->x == doctest::Approx(-5));

  // Smooth: through every key, easing past them (not linear between).
  keys = {key(0, 0, RigEase::Smooth), key(1, 10, RigEase::Smooth), key(2, 0, RigEase::Smooth)};
  CHECK(sampleKeys(keys, 1)->x == doctest::Approx(10));
  CHECK(sampleKeys(keys, 0.5)->x > 5);
  CHECK(sampleKeys(keys, 0.5)->x == doctest::Approx(sampleKeys(keys, 1.5)->x));

  // Bezier with flat handles: an ease in and out, half way at the middle.
  keys = {key(0, 0, RigEase::Bezier), key(1, 10, RigEase::Bezier)};
  CHECK(sampleKeys(keys, 0.5)->x == doctest::Approx(5).epsilon(1e-3));
  CHECK(sampleKeys(keys, 0.1)->x < 1);
}

TEST_CASE("an animation's clock loops, holds or ends") {
  RigAnimation a;
  a.length = 2;
  a.loop = RigLoop::Loop;
  CHECK(*animationTime(a, 5) == doctest::Approx(1));
  a.loop = RigLoop::Hold;
  CHECK(*animationTime(a, 5) == doctest::Approx(2));
  a.loop = RigLoop::Once;
  CHECK(*animationTime(a, 1.5) == doctest::Approx(1.5));
  CHECK_FALSE(animationTime(a, 2.5));
}

TEST_CASE("the placed models' library leaves the character folder's rigs out") {
  const auto dir = scratch("library");
  std::filesystem::create_directories(dir / "character");
  std::filesystem::create_directories(dir / "decor");
  const char* cube = R"({"resolution": {"width": 16, "height": 16}, "elements": [
    {"name": "box", "from": [0, 0, 0], "to": [1, 1, 1], "faces": {}}], "outliner": [], "textures": []})";
  std::ofstream(dir / "character" / "Bob.bbmodel") << cube;
  std::ofstream(dir / "decor" / "box.bbmodel") << cube;
  ModelLibrary library;
  library.load(dir);
  CHECK(library.find("decor_box"));
  CHECK_FALSE(library.find("character_Bob"));
}

TEST_CASE("a posed rig's faces: corner, edges right and down seen from outside, pixel map, normal") {
  const Rig rig = readRig("faces", kRig);
  std::vector<float> faces;
  appendRigFaces(rig, restPose(rig), Mat4::identity(), 3, faces);
  REQUIRE(faces.size() == 3 * kRigFaceFloats);  // the belly's north and south, the arm's east
  const auto face = [&](int i) { return &faces[i * kRigFaceFloats]; };
  // Cubes in file order, faces +x -x +y -y +z -z: the belly's south, then its north.
  const float* south = face(0);
  const float* north = face(1);
  // North (-z): seen from the front, u runs toward -x and v down, from the top right.
  CHECK(north[0] == doctest::Approx(4.5));
  CHECK(north[1] == doctest::Approx(16.5));
  CHECK(north[2] == doctest::Approx(-2.5));
  CHECK(north[3] == 3);  // the skin's layer
  CHECK(north[4] == doctest::Approx(-9));
  CHECK(north[9] == doctest::Approx(-6));
  CHECK(north[7] == doctest::Approx(0));   // pixel u at the corner
  CHECK(north[11] == doctest::Approx(0));  // pixel v
  CHECK(north[12] == doctest::Approx(16));  // a pixel step along s
  CHECK(north[15] == doctest::Approx(10));  // along t
  CHECK(north[18] == doctest::Approx(-1));  // the normal, -z
  // South (+z), turned a half and mirrored: from (0, 10) back along both.
  CHECK(south[0] == doctest::Approx(-4.5));
  CHECK(south[7] == doctest::Approx(0));
  CHECK(south[11] == doctest::Approx(10));
  CHECK(south[12] == doctest::Approx(16));
  CHECK(south[15] == doctest::Approx(-10));
  CHECK(south[18] == doctest::Approx(1));
  // East (+x): u toward -z.
  const float* east = face(2);
  CHECK(east[2] == doctest::Approx(1));
  CHECK(east[6] == doctest::Approx(-2));
  CHECK(east[16] == doctest::Approx(1));

  // Placed: at the feet, units to metres, a quarter turn left faces the front (-z) west.
  faces.clear();
  appendRigFaces(rig, restPose(rig), rigPlacement({1, 2, 3}, std::numbers::pi / 2), 0, faces);
  const double unit = kBlockMetres / kModelUnits;
  const float* placed = &faces[kRigFaceFloats];
  CHECK(placed[16] == doctest::Approx(-1));  // the front's normal, now -x
  CHECK(placed[18] == doctest::Approx(0).epsilon(1e-6));
  CHECK(placed[1] == doctest::Approx(2 + 16.5 * unit));
  CHECK(placed[0] == doctest::Approx(1 - 2.5 * unit));
  CHECK(placed[2] == doctest::Approx(3 - 4.5 * unit));
}

TEST_CASE("a posed rig's boxes: rows take each cube's corners to its half sides, inside the sphere") {
  const Rig rig = readRig("boxes", kRig);
  const Mat4 place = rigPlacement({1, 2, 3}, 0.7);
  const std::vector<Mat4> bones = boneMatrices(rig, restPose(rig));
  std::vector<float> boxes;
  Vec3 centre;
  double radius = 0;
  const std::vector<float> albedo(rig.cubes.size(), 65536.0f * 10 + 256.0f * 20 + 30);
  std::vector<RigCubeFaces> faces;
  std::vector<float> drawn;
  appendRigFaces(rig, restPose(rig), place, 0, drawn, &faces);
  REQUIRE(appendRigBoxes(rig, restPose(rig), place, albedo, faces, kMaxRigBoxes, boxes, centre, radius) == rig.cubes.size());
  REQUIRE(boxes.size() == rig.cubes.size() * kRigBoxFloats);
  for (size_t i = 0; i < rig.cubes.size(); ++i) {
    const float* b = &boxes[i * kRigBoxFloats];
    const RigCube& cube = rig.cubes[i];
    const Mat4 m = place * cubeMatrix(rig, cube, bones);
    CHECK(b[15] == albedo[i]);
    CHECK(b[16] == faces[i].first);
    CHECK(b[17] == faces[i].mask);
    for (int k = 0; k < 8; ++k) {
      const double x = (k & 1) ? cube.to.x : cube.from.x, y = (k & 2) ? cube.to.y : cube.from.y, z = (k & 4) ? cube.to.z : cube.from.z;
      const auto w = m.apply(x, y, z, 1);
      for (int a = 0; a < 3; ++a) {
        const float* row = &b[4 * a];
        const double local = row[0] * w[0] + row[1] * w[1] + row[2] * w[2] + row[3];
        CHECK(std::abs(local) == doctest::Approx(b[12 + a]).epsilon(1e-4));
      }
      const double dx = w[0] - centre.x, dy = w[1] - centre.y, dz = w[2] - centre.z;
      CHECK(std::sqrt(dx * dx + dy * dy + dz * dz) <= radius + 1e-4);
    }
  }
}

TEST_CASE("an animation's rotation keys turn a bone as its group's own rotation does") {
  const Rig rig = readRig("keyturn", kRig);
  const int arm = rig.bone("Arm");
  REQUIRE(arm >= 0);
  RigAnimation anim;
  anim.name = "turn";
  anim.loop = RigLoop::Hold;
  RigTrack track;
  track.bone = arm;
  RigKey key;
  key.pre = key.post = {30, 50, 70};
  track.keys[0].push_back(key);
  anim.tracks.push_back(track);
  RigPose pose = restPose(rig);
  applyAnimation(rig, anim, 0, 1, pose);
  Rig turned = rig;
  turned.bones[arm].rotation = turned.bones[arm].rotation + Vec3{30, 50, 70};
  const auto a = boneMatrices(rig, pose), b = boneMatrices(turned, restPose(turned));
  checkNear(posedPoint(rig, arm, {4, 10, 0}, a), posedPoint(turned, arm, {4, 10, 0}, b));
  checkNear(posedPoint(rig, arm, {6, 18, 2}, a), posedPoint(turned, arm, {6, 18, 2}, b));
}
