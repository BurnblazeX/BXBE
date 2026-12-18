// --- The material table (world/materials.h): assets/materials.json ---
#include <doctest/doctest.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <thread>
#include <vector>

#include "engine/world/materials.h"

using namespace bxbe;

namespace {

std::string shippedText() {
  std::ifstream in(std::filesystem::path(BXBE_SOURCE_DIR) / "assets/materials.json", std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

MaterialFile parsed(std::string_view text) {
  std::string error;
  auto f = parseMaterialProps(text, &error);
  INFO(error);
  REQUIRE(f.has_value());
  return *f;
}

}  // namespace

TEST_CASE("material props pack into 32 bits and back") {
  MaterialProps p;
  p.flammability = 3, p.porosity = 5, p.friction = 6, p.hardness = 1, p.fuel = 7, p.moisture = 4;
  p.conductive = true, p.dust = 2;
  CHECK(unpackMaterialProps(packMaterialProps(p)) == p);
  p.conductive = false, p.reflective = true, p.dust = -1;
  const MaterialProps back = unpackMaterialProps(packMaterialProps(p));
  CHECK(back == p);
  CHECK(back.dustLevel() == (5 + 7 - 1) / 2);
  // The dust level the GPU reads is in the word whether it was given or worked out.
  CHECK(((packMaterialProps(p) >> 18) & 7u) == static_cast<uint32_t>(p.dustLevel()));
}

TEST_CASE("the shipped materials.json reads without trouble") {
  const MaterialFile f = parsed(shippedText());
  CHECK(f.defaults.porosity == 2);
  CHECK(f.defaults.friction == 4);
  CHECK(f.defaults.burnsTo == kNoMaterial);
  for (const std::string& w : f.warnings) {
    INFO(w);
    CHECK(w.find("goes round") == std::string::npos);
    CHECK(w.find("isn't a field") == std::string::npos);
    CHECK(w.find("taken as") == std::string::npos);
  }
  setMaterialProps(f);
  const MaterialProps planks = materialProps(materialId("woodPlanks"));
  CHECK(planks.flammability == 4);
  CHECK(planks.fuel == 5);
  CHECK(planks.burnsTo == materialId("charredWood"));
  CHECK(materialProps(materialId("ironPlate")).conductive);
  CHECK(materialProps(materialId("marble")).reflective);
  CHECK(materialProps(materialId("grass")).burnsTo == materialId("ash"));
}

TEST_CASE("a row takes the defaults for what it leaves out") {
  setMaterialProps(parsed(R"({"defaults": {"friction": 6, "moisture": 2}, "testRowA": {"hardness": 7}})"));
  const MaterialProps a = materialProps(materialId("testRowA"));
  CHECK(a.hardness == 7);
  CHECK(a.friction == 6);
  CHECK(a.moisture == 2);
  CHECK(a.porosity == 2);  // the built-in default
  // A material the file doesn't name, and one added after it loaded, take the defaults.
  CHECK(materialProps(materialId("testNotInFile")).friction == 6);
  CHECK(materialProps(kNoMaterial).friction == 6);
}

TEST_CASE("unknown names are added and said") {
  const size_t before = materialCount();
  const MaterialFile f = parsed(R"({"testNewMaterialX": {"fuel": 2, "burnsTo": "testNewMaterialY"}})");
  CHECK(materialCount() == before + 2);
  bool saidX = false, saidY = false;
  for (const std::string& w : f.warnings) {
    saidX = saidX || w.find("testNewMaterialX: a new material") != std::string::npos;
    saidY = saidY || w.find("testNewMaterialY is a new material") != std::string::npos;
  }
  CHECK(saidX);
  CHECK(saidY);
  setMaterialProps(f);
  CHECK(materialProps(materialId("testNewMaterialX")).burnsTo == materialId("testNewMaterialY"));
}

TEST_CASE("out of range values are clamped and said") {
  const MaterialFile f = parsed(R"({"testClamp": {"fuel": 12, "porosity": -3, "dust": 2.4}})");
  setMaterialProps(f);
  const MaterialProps p = materialProps(materialId("testClamp"));
  CHECK(p.fuel == 7);
  CHECK(p.porosity == 0);
  CHECK(p.dust == 2);
  CHECK(f.warnings.size() >= 3);
}

TEST_CASE("burnsTo chains that come back round are reported") {
  const MaterialFile f =
      parsed(R"({"testBurnA": {"burnsTo": "testBurnB"}, "testBurnB": {"burnsTo": "testBurnC"}, "testBurnC": {"burnsTo": "testBurnA"},
                 "testBurnD": {"burnsTo": "testBurnA"}, "testBurnE": {"burnsTo": null}})");
  const std::vector<std::string> cycles = burnCycles(f);
  REQUIRE(cycles.size() == 1);
  CHECK(cycles[0] == "testBurnA -> testBurnB -> testBurnC -> testBurnA");
  setMaterialProps(f);
  CHECK(materialProps(materialId("testBurnE")).burnsTo == kNoMaterial);
}

TEST_CASE("a bad file is refused and leaves the last in place") {
  setMaterialProps(parsed(R"({"testKeep": {"fuel": 3}})"));
  std::string error;
  CHECK_FALSE(parseMaterialProps("[1, 2]", &error).has_value());
  CHECK_FALSE(error.empty());
  CHECK_FALSE(parseMaterialProps(R"({"testKeep": 5})", &error).has_value());
  CHECK(materialProps(materialId("testKeep")).fuel == 3);
}

TEST_CASE("readers on other threads see whole rows while the file reloads") {
  const MaterialFile one = parsed(R"({"testRace": {"flammability": 1, "fuel": 1, "hardness": 1}})");
  const MaterialFile seven = parsed(R"({"testRace": {"flammability": 7, "fuel": 7, "hardness": 7}})");
  const MaterialId id = materialId("testRace");
  setMaterialProps(one);
  std::atomic<bool> done{false};
  std::atomic<int> mixed{0};
  std::vector<std::thread> readers;
  for (int i = 0; i < 4; ++i) {
    readers.emplace_back([&] {
      while (!done.load()) {
        const MaterialProps p = materialProps(id);
        if (!(p.flammability == p.fuel && p.fuel == p.hardness && (p.fuel == 1 || p.fuel == 7))) ++mixed;
      }
    });
  }
  for (int i = 0; i < 2000; ++i) setMaterialProps(i % 2 ? one : seven);
  done = true;
  for (std::thread& t : readers) t.join();
  CHECK(mixed.load() == 0);
}

TEST_CASE("model materials by name") {
  setModelMaterials({{"decor_testChair", materialId("woodPlanks")}});
  CHECK(modelMaterial("decor_testChair") == materialId("woodPlanks"));
  CHECK(modelMaterial("decor_none") == kNoMaterial);
  setModelMaterials({});
}
