// --- The job system (engine/jobs.h) ---
#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <future>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

#include "engine/jobs.h"
#include "engine/render/terrain_mesh.h"
#include "engine/world/zone.h"
#include "golden.h"

using namespace bxbe;

TEST_CASE("jobs: async runs on a worker and returns its result") {
  CHECK(jobs::workers() >= 1);
  std::future<int> f = jobs::async([] { return jobs::onWorker() ? 42 : -1; });
  CHECK(f.get() == 42);
  CHECK_FALSE(jobs::onWorker());
}

TEST_CASE("jobs: an exception comes back through the future") {
  std::future<int> f = jobs::async([]() -> int { throw std::runtime_error("boom"); });
  CHECK_THROWS_AS(f.get(), std::runtime_error);
}

TEST_CASE("jobs: parallelFor covers every index once") {
  for (const size_t n : {size_t{0}, size_t{1}, size_t{7}, size_t{1000}, size_t{100003}}) {
    for (const size_t grain : {size_t{0}, size_t{1}, size_t{64}, size_t{1} << 20}) {
      std::vector<std::atomic<int>> hits(n);
      std::atomic<bool> badRange{false};
      jobs::parallelFor(n, grain, [&](size_t b, size_t e) {
        if (b >= e || e > n) badRange = true;
        for (size_t i = b; i < e; ++i) hits[i].fetch_add(1);
      });
      size_t once = 0;
      for (auto& h : hits) once += h.load() == 1;
      CAPTURE(n);
      CAPTURE(grain);
      CHECK_FALSE(badRange.load());
      CHECK(once == n);
    }
  }
}

TEST_CASE("jobs: parallelFor rethrows a range's exception once all are done") {
  std::atomic<int> running{0};
  CHECK_THROWS_AS(jobs::parallelFor(1000, 1,
                                    [&](size_t b, size_t) {
                                      running.fetch_add(1);
                                      if (b == 500) throw std::logic_error("range");
                                      running.fetch_sub(1);
                                    }),
                  std::logic_error);
  CHECK(running.load() == 1);  // only the thrower left its count
}

TEST_CASE("jobs: parallelFor inside jobs finishes with every worker busy") {
  // More jobs than workers, each splitting a loop: helpers queue behind the
  // jobs, so each job must be able to finish its loop alone.
  const int count = jobs::workers() * 2 + 1;
  std::vector<std::future<long long>> done;
  for (int j = 0; j < count; ++j) {
    done.push_back(jobs::async([] {
      std::atomic<long long> sum{0};
      jobs::parallelFor(10000, 16, [&](size_t b, size_t e) {
        long long s = 0;
        for (size_t i = b; i < e; ++i) s += static_cast<long long>(i);
        sum.fetch_add(s);
      });
      return sum.load();
    }));
  }
  for (auto& f : done) {
    REQUIRE(f.wait_for(std::chrono::seconds(30)) == std::future_status::ready);
    CHECK(f.get() == 10000LL * 9999 / 2);
  }
}

TEST_CASE("jobs: parallelFor uses more than one thread") {
  if (jobs::workers() < 2) return;
  std::mutex m;
  std::vector<std::thread::id> seen;
  jobs::parallelFor(64, 1, [&](size_t, size_t) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    std::lock_guard lock(m);
    if (std::find(seen.begin(), seen.end(), std::this_thread::get_id()) == seen.end())
      seen.push_back(std::this_thread::get_id());
  });
  CHECK(seen.size() >= 2);
}

TEST_CASE("jobs: chunks meshed together equal each meshed alone") {
  World w;
  w.load(unpackZone(golden::bytes(golden::dir() / "dev_level.raw")), "dev_level");
  std::vector<std::pair<int, int>> chunks;
  w.blocks().forEachChunk([&](int cx, int cz, std::span<const uint16_t>, std::span<const Block>) { chunks.push_back({cx, cz}); });
  REQUIRE(chunks.size() > 1);
  const std::vector<TerrainMesh> together = meshChunks(w, chunks);
  REQUIRE(together.size() == chunks.size());
  for (size_t i = 0; i < chunks.size(); ++i) {
    TerrainMesh alone;
    meshChunk(w, chunks[i].first, chunks[i].second, alone);
    const TerrainMesh& m = together[i];
    CAPTURE(i);
    REQUIRE(m.vertices.size() == alone.vertices.size());
    CHECK((m.vertices.empty() || std::memcmp(m.vertices.data(), alone.vertices.data(), m.vertices.size() * sizeof(TerrainVertex)) == 0));
    CHECK(m.indices == alone.indices);
    CHECK(m.cutIndices == alone.cutIndices);
    CHECK(m.blendIndices == alone.blendIndices);
    CHECK(m.glassCutIndices == alone.glassCutIndices);
    CHECK(m.blendFaces.size() == alone.blendFaces.size());
  }
}
