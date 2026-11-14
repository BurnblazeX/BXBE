// --- BXBE tests (doctest) ---
//
// Headless; run with `ctest --preset debug`. WebBXB's test outputs become
// golden data here as core/ is ported (plan §10, B1).
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <cstring>

#include "version.h"

TEST_CASE("the version follows A##//##") {
  CHECK(std::strlen(bxbe::VERSION) >= 7);
  CHECK(std::strncmp(bxbe::VERSION + 3, "//", 2) == 0);
}
