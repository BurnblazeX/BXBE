// --- The store: the saved tier and the crash guard ---
#include <doctest/doctest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>

#include "engine/store.h"

using namespace bxbe;
namespace fs = std::filesystem;

namespace {

struct TempDir {
  fs::path path;
  TempDir() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    path = fs::temp_directory_path() / ("bxbe_store_test_" + std::to_string(stamp));
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

}  // namespace

TEST_CASE("the tier is saved and read back") {
  TempDir dir;
  Store store(dir.path);
  CHECK_FALSE(store.loadTier());
  store.saveTier(Tier::B);
  CHECK(store.loadTier() == Tier::B);
  store.saveTier(Tier::C);
  CHECK(store.loadTier() == Tier::C);
}

TEST_CASE("a tier file from before the rename still reads") {
  TempDir dir;
  Store store(dir.path);
  store.saveText("tier.txt", "hardware\n");
  CHECK(store.loadTier() == Tier::A);
  store.saveText("tier.txt", "potato\n");
  CHECK(store.loadTier() == Tier::C);
  store.saveTier(Tier::B);
  CHECK(store.loadTier() == Tier::B);
}

TEST_CASE("a tier file that isn't a tier reads as none") {
  TempDir dir;
  Store store(dir.path);
  store.saveText("tier.txt", "ultra\n");
  CHECK_FALSE(store.loadTier());
}

TEST_CASE("the crash guard") {
  TempDir dir;
  Store store(dir.path);
  CHECK_FALSE(store.beginSession());  // first run
  store.endSession();
  CHECK_FALSE(store.beginSession());  // the last run exited cleanly
  // no endSession: this run "crashed"
  CHECK(store.beginSession());
  store.endSession();
  CHECK_FALSE(fs::exists(dir.path / "running.lock"));
}
