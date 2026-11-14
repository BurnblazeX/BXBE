// --- Seeded randomness: WebBXB's outputs exactly (core/rng.js, rng.test.mjs) ---
#include <doctest/doctest.h>

#include <numeric>
#include <set>
#include <vector>

#include "engine/sim/rng.h"
#include "golden.h"

using namespace bxbe;

namespace {

uint32_t u(const JsonValue& v) { return static_cast<uint32_t>(v.asNumber()); }

}  // namespace

TEST_CASE("hashes match WebBXB's") {
  const JsonValue g = golden::json("rng.json");
  CHECK(static_cast<int>(g.get("version")->asNumber()) == kRngVersion);
  for (const JsonValue& m : g.get("mix")->asArray()) CHECK(mix32(u(m.asArray()[0])) == u(m.asArray()[1]));
  for (const JsonValue& s : g.get("strings")->asArray()) {
    const std::string text = s.asArray()[0].asString();
    CAPTURE(text);
    CHECK(hashString(text) == u(s.asArray()[1]));
  }
  for (const JsonValue& h : g.get("hash")->asArray()) {
    std::vector<HashPart> parts;
    for (const JsonValue& p : h.asArray()[0].asArray()) {
      if (p.isString()) parts.emplace_back(std::string_view(p.asString()));
      else parts.emplace_back(static_cast<int64_t>(p.asNumber()));
    }
    const std::string label = writeJson(h.asArray()[0]);
    CAPTURE(label);
    CHECK(hash32(parts) == u(h.asArray()[1]));
  }
  CHECK(chunkSeed(12345, 2, -1, "scatter") == 1823408089u);
}

TEST_CASE("seeds read as WebBXB reads them") {
  const JsonValue g = golden::json("rng.json");
  for (const JsonValue& s : g.get("seeds")->asArray()) {
    const auto& a = s.asArray();
    const std::string text = a[0].asString();
    CAPTURE(text);
    const auto canonical = normaliseSeed(text);
    CHECK(canonical.has_value() == !a[1].isNull());
    if (canonical) {
      CHECK(*canonical == a[1].asString());
      CHECK(seedKey(text) == u(a[2]));
    }
  }
  CHECK(seedKey(" 007") == seedKey("7"));
  CHECK_FALSE(seedKey("   "));
  const std::string fresh = randomSeed();
  CHECK(normaliseSeed(fresh) == fresh);  // a whole number, already canonical
  CHECK(randomSeed() != randomSeed());
}

TEST_CASE("streams match WebBXB's, draw by draw") {
  const JsonValue g = golden::json("rng.json");
  Rng r1 = Rng::seeded(1);
  for (const JsonValue& v : g.get("first")->asArray()) CHECK(r1.u32() == u(v));
  Rng r = Rng::fromParts({"village", -3, 7});
  for (const JsonValue& c : g.get("calls")->asArray()) {
    const std::string kind = c.asArray()[0].asString();
    const JsonValue& want = c.asArray()[1];
    CAPTURE(kind);
    if (kind == "u32") CHECK(r.u32() == u(want));
    else if (kind == "int6") CHECK(r.below(6) == u(want));
    else if (kind == "range") CHECK(r.range(10, 20) == static_cast<int64_t>(want.asNumber()));
    else if (kind == "float") CHECK(r.real() == want.asNumber());
    else if (kind == "chance") CHECK(r.chance(0.3) == want.asBool());
    else if (kind == "int32") CHECK(r.below(uint64_t{1} << 32) == u(want));
    else if (kind == "int7") CHECK(r.below(7) == u(want));
  }
  std::vector<int> list(10);
  std::iota(list.begin(), list.end(), 0);
  r.shuffle(std::span(list));
  std::vector<int> shuffled;
  for (const JsonValue& v : g.get("shuffled")->asArray()) shuffled.push_back(static_cast<int>(v.asNumber()));
  CHECK(list == shuffled);
  const double weights[] = {1, 0, 3, 0.5};
  for (const JsonValue& v : g.get("picks")->asArray()) CHECK(r.weighted(weights) == static_cast<size_t>(v.asNumber()));
  const auto state = r.state();
  for (int i = 0; i < 4; ++i) CHECK(state[i] == u(g.get("state")->asArray()[i]));
  Rng resumed(state);
  for (const JsonValue& v : g.get("resumed")->asArray()) CHECK(resumed.u32() == u(v));
}

TEST_CASE("noise matches WebBXB's") {
  const JsonValue g = golden::json("rng.json");
  for (const JsonValue& n : g.get("noise")->asArray()) {
    const auto& a = n.asArray();
    CHECK(valueNoise2(7, a[0].asNumber(), a[1].asNumber()) == a[2].asNumber());
  }
  for (const JsonValue& n : g.get("fbm")->asArray()) {
    const auto& a = n.asArray();
    CHECK(fbm2(7, a[0].asNumber() * 3, a[1].asNumber() * 3) == a[2].asNumber());
  }
}

TEST_CASE("seeds spread, and draws are fair") {
  std::set<uint32_t> seeds;
  for (int cx = -32; cx < 32; ++cx) {
    for (int cz = -32; cz < 32; ++cz) seeds.insert(chunkSeed(1, cx, cz, "scatter"));
  }
  CHECK(seeds.size() == 4096);
  CHECK(chunkSeed(1, 0, 0, "scatter") != chunkSeed(1, 0, 0, "terrain"));
  CHECK(hash32({"a"}) != hash32({hashString("a")}));
  Rng r = Rng::seeded(99);
  int counts[6] = {};
  const int n = 60000;
  double lo = 1, hi = 0;
  for (int i = 0; i < n; ++i) {
    ++counts[r.below(6)];
    const double f = r.real();
    lo = std::min(lo, f);
    hi = std::max(hi, f);
  }
  for (int c : counts) CHECK(std::abs(c - n / 6) < n / 6 * 0.03);
  CHECK(lo >= 0);
  CHECK(hi < 1);
  for (int i = 0; i < 20; ++i) CHECK(r.below(1) == 0);
}

