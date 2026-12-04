// --- Generated trees: grown as WebBXB grows them (core/treegen.js) ---
#include <doctest/doctest.h>

#include <bit>
#include <cmath>
#include <string>

#include "engine/world/model.h"
#include "engine/world/trees.h"
#include "golden.h"

using namespace bxbe;

namespace {

int num(const JsonValue& v) { return static_cast<int>(v.asNumber()); }

}  // namespace

TEST_CASE("oaks grow as WebBXB grows them, cell for cell") {
  const JsonValue g = golden::json("trees.json");
  const TreeSpecies* oak = findTreeSpecies("oak");
  REQUIRE(oak);
  for (const JsonValue& e : g.asArray()) {
    const int64_t seed = static_cast<int64_t>(e.get("seed")->asNumber());
    const int age = num(*e.get("age"));
    const std::string blocked = e.get("blocked")->isNull() ? "" : e.get("blocked")->asString();
    CAPTURE(seed);
    CAPTURE(age);
    CAPTURE(blocked);
    // Grown by the rules WebBXB's oak was: ours differ (trees.cpp), and only
    // change the leaves.
    TreeSpecies s = *oak;
    s.leafRules.clear();
    for (const JsonValue& r : e.get("leafRules")->asArray()) {
      s.leafRules.push_back({num(r.asArray()[0]), num(r.asArray()[1]), num(r.asArray()[2])});
    }
    TreeBlocked block;
    if (blocked == "roof") block = [](int, int y, int) { return y >= 14; };
    if (blocked == "wall") block = [](int x, int y, int) { return x == 3 && y < 8; };
    const GrownTree t = growTree(s, seed, age, block);
    CHECK(t.fork == num(*e.get("fork")));
    CHECK(t.clearance == num(*e.get("clearance")));
    CHECK(t.flare == num(*e.get("flare")));

    const auto& nodes = e.get("nodes")->asArray();
    REQUIRE(t.nodes.size() == nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
      const auto& n = nodes[i].asArray();
      CAPTURE(i);
      REQUIRE(t.nodes[i].at == TreeCell{num(n[0]), num(n[1]), num(n[2])});
      CHECK(std::abs(t.nodes[i].r - n[3].asNumber()) < 1e-12);
      CHECK(t.nodes[i].parent == num(n[4]));
    }
    const auto& leaves = e.get("leaves")->asArray();
    REQUIRE(t.leaves.size() == leaves.size());
    for (size_t i = 0; i < leaves.size(); ++i) {
      const auto& l = leaves[i].asArray();
      CAPTURE(i);
      REQUIRE(t.leaves[i].first == TreeCell{num(l[0]), num(l[1]), num(l[2])});
      CHECK(t.leaves[i].second == num(l[3]));
    }

    const TreeBoxes b = treeBoxes(t);
    auto boxesMatch = [](const std::vector<TreeBox>& ours, const JsonValue& theirs) {
      const auto& list = theirs.asArray();
      REQUIRE(ours.size() == list.size());
      for (size_t i = 0; i < list.size(); ++i) {
        const auto& v = list[i].asArray();
        CAPTURE(i);
        CHECK(ours[i] == TreeBox{num(v[0]), num(v[1]), num(v[2]), num(v[3]), num(v[4]), num(v[5])});
      }
    };
    boxesMatch(b.wood, *e.get("wood"));
    boxesMatch(b.leaves, *e.get("leafBoxes"));
    CHECK(b.all.size() == static_cast<size_t>(num(*e.get("all"))));
    const auto& shown = e.get("shown")->asArray();
    REQUIRE(b.shown.size() == shown.size());
    for (size_t i = 0; i < shown.size(); ++i) {
      const auto& c = shown[i].asArray();
      CAPTURE(i);
      CHECK(b.shown[i].at == TreeCell{num(c[0]), num(c[1]), num(c[2])});
      CHECK(std::abs(b.shown[i].height - c[3].asNumber()) < 1e-12);
      CHECK(b.shown[i].faces == num(c[4]));
    }
  }
}

TEST_CASE("our oak's own leaf rules grow a full crown on the same wood") {
  const TreeSpecies* oak = findTreeSpecies("oak");
  REQUIRE(oak);
  const GrownTree t = growTree(*oak, 4, 100);
  const TreeBoxes b = treeBoxes(t);
  CHECK(b.wood.size() > 10);
  CHECK(b.all.size() > 500);
  CHECK(b.shown.size() > 200);
  // The same seed, the same tree.
  const GrownTree again = growTree(*oak, 4, 100);
  CHECK(again.leaves.size() == t.leaves.size());
}

// A young tree's root is a hidden twig on the leaf grid's floor; its step down
// left the grid (Debug's vector check caught it at age 40).
TEST_CASE("young trees grow at every age") {
  const TreeSpecies* oak = findTreeSpecies("oak");
  REQUIRE(oak);
  for (const int64_t seed : {1, 4, 838729}) {
    for (int age = 1; age <= 80; ++age) {
      CAPTURE(seed);
      CAPTURE(age);
      CHECK(!growTree(*oak, seed, age).nodes.empty());
    }
  }
}

TEST_CASE("tree names") {
  const auto n = parseTreeName("tree_oak#-838729@500");
  REQUIRE(n);
  CHECK(n->species == "oak");
  CHECK(n->seed == -838729);
  CHECK(n->age == 500);
  CHECK(treeName("oak", 4, 100) == "tree_oak#4@100");
  CHECK_FALSE(parseTreeName("decor_torch"));
  CHECK_FALSE(parseTreeName("tree_oak#x@5"));
  CHECK_FALSE(parseTreeName("tree_oak#4"));
}

TEST_CASE("bark runs up the trunk and its foot, and along the limbs") {
  const TreeSpecies* oak = findTreeSpecies("oak");
  REQUIRE(oak);
  const GrownTree tree = growTree(*oak, 838729, 500);
  const Model m = treeModel(*oak, "tree_oak#838729@500", tree, 24);
  const size_t boxes = treeBoxes(tree).wood.size();  // the pieces of split faces come after
  REQUIRE(m.cubes.size() >= boxes);
  int limbs = 0;
  for (size_t i = 0; i < boxes; ++i) {
    const ModelCube& c = m.cubes[i];
    const int ex = c.max[0] - c.min[0], ey = c.max[1] - c.min[1], ez = c.max[2] - c.min[2];
    const bool alongX = ex > ey && ex > ez, alongZ = ez > ey && ez > ex;
    limbs += alongX || alongZ;
    // A side face's grain (v): along the limb, else up.
    for (const int d : {0, 1, 4, 5}) {
      const int normal = d / 2;
      const int want = alongX && normal != 0 ? 0 : alongZ && normal != 2 ? 2 : 1;
      if (c.faces[d]) CHECK(c.faces[d]->v.axis == want);
    }
  }
  CHECK(limbs > 0);
  // The root flare: wider than tall, its grain up.
  const ModelCube& foot = m.cubes[boxes - 1];
  CHECK(foot.min[1] == 0);
  if (foot.faces[4]) CHECK(foot.faces[4]->v.axis == 1);
}

TEST_CASE("no two wood faces share a patch of one plane (z-fighting at joints)") {
  const TreeSpecies* oak = findTreeSpecies("oak");
  REQUIRE(oak);
  for (const auto [seed, age] : {std::pair{838729, 500}, std::pair{4, 100}, std::pair{1, 160}}) {
    const Model m = treeModel(*oak, "t", growTree(*oak, seed, age), 24);
    int fights = 0, faces = 0;
    for (size_t i = 0; i < m.cubes.size(); ++i) {
      for (int d = 0; d < 6; ++d) {
        if (!m.cubes[i].faces[d]) continue;
        ++faces;
        const int axis = d / 2, t1 = (axis + 1) % 3, t2 = (axis + 2) % 3;
        const auto plane = [&](const ModelCube& c) { return d % 2 ? c.min[axis] : c.max[axis]; };
        for (size_t j = i + 1; j < m.cubes.size(); ++j) {
          const ModelCube &a = m.cubes[i], &b = m.cubes[j];
          if (!b.faces[d] || plane(a) != plane(b)) continue;
          fights += std::max(a.min[t1], b.min[t1]) < std::min(a.max[t1], b.max[t1]) &&
                    std::max(a.min[t2], b.min[t2]) < std::min(a.max[t2], b.max[t2]);
        }
      }
    }
    CHECK(faces > 0);
    CHECK(fights == 0);
  }
}

TEST_CASE("leaf faces merge into quads, every face covered once") {
  const TreeSpecies* oak = findTreeSpecies("oak");
  REQUIRE(oak);
  const TreeBoxes b = treeBoxes(growTree(*oak, 838729, 500));
  size_t faces = 0;
  for (const ShownLeaf& c : b.shown) faces += std::popcount(static_cast<unsigned>(c.faces));
  for (const int span : {1, 2, 3, 4, 64}) {
    const auto quads = mergeLeafFaces(b.shown, span);
    double area = 0;
    for (const LeafQuad& q : quads) area += 4 * q.half1 * q.half2;
    MESSAGE("span " << span << ": " << quads.size() << " quads for " << faces << " faces");
    CHECK(area == doctest::Approx(static_cast<double>(faces)));
    if (span == 1) CHECK(quads.size() == faces);
  }
}
