// --- The shader list, slangc's arguments and the pipeline cache's header ---
#include <doctest/doctest.h>

#include <algorithm>
#include <cstring>
#include <vector>

#include "engine/caps.h"
#include "engine/pipecache.h"
#include "engine/shaders.h"

using namespace bxbe;

TEST_CASE("the shader list parses, and refuses bad lines") {
  std::string error;
  auto list = parseShaderList("# comment\n\nblur  blur.slang  main  compute  # trailing\nui.frag ui.slang fs fragment\n",
                              &error);
  REQUIRE(list.size() == 2);
  CHECK(list[0].name == "blur");
  CHECK(list[0].stage == VK_SHADER_STAGE_COMPUTE_BIT);
  CHECK(list[1].entry == "fs");
  CHECK(list[1].stage == VK_SHADER_STAGE_FRAGMENT_BIT);

  CHECK(parseShaderList("blur blur.slang main geometry\n", &error).empty());
  CHECK(error.find("geometry") != std::string::npos);
  CHECK(parseShaderList("blur blur.slang\n", &error).empty());
  CHECK(error.find("line 1") != std::string::npos);
  CHECK(parseShaderList("blur blur.slang main compute b\n", &error).empty());
}

TEST_CASE("an entry marked a gets a Tier A twin built with ray queries") {
  std::string error;
  auto list = parseShaderList("sun texelsun.slang sunMain compute a\nblur blur.slang main compute\n", &error);
  REQUIRE(list.size() == 3);
  CHECK(!list[0].tierA);
  CHECK(list[1].name == "sun.a");
  CHECK(list[1].tierA);
  CHECK(list[1].entry == "sunMain");
  CHECK(!list[2].tierA);
  const auto args = slangcArgs(list[1], "shaders", "out/sun.a.spv");
  CHECK(std::find(args.begin(), args.end(), "spirv_1_4") != args.end());
  CHECK(std::find(args.begin(), args.end(), "-DTIER_A=1") != args.end());
  const auto base = slangcArgs(list[0], "shaders", "out/sun.spv");
  CHECK(std::find(base.begin(), base.end(), "spirv_1_3") != base.end());
}

TEST_CASE("the repository's shader list names files that exist") {
  const std::filesystem::path dir = std::filesystem::path(BXBE_SOURCE_DIR) / "shaders";
  std::string error;
  const auto list = readShaderList(dir / "shaders.list", &error);
  INFO(error);
  REQUIRE_FALSE(list.empty());
  for (const auto& e : list) CHECK(std::filesystem::exists(dir / e.source));
}

TEST_CASE("slangc targets SPIR-V 1.3 for Vulkan 1.1") {
  const ShaderEntry e{"output.frag", "output.slang", "fsMain", VK_SHADER_STAGE_FRAGMENT_BIT};
  const auto args = slangcArgs(e, "src", "out/output.frag.spv");
  auto after = [&](const std::string& flag) {
    auto it = std::find(args.begin(), args.end(), flag);
    return it == args.end() || it + 1 == args.end() ? std::string() : *(it + 1);
  };
  CHECK(after("-profile") == "spirv_1_3");
  CHECK(after("-entry") == "fsMain");
  CHECK(after("-stage") == "fragment");
  CHECK(std::find(args.begin(), args.end(), "-g") == args.end());  // debug info needs an extension
}

namespace {

std::vector<uint8_t> header(uint32_t vendor, uint32_t device, const std::array<uint8_t, 16>& uuid) {
  std::vector<uint8_t> data(32 + 100);
  const uint32_t words[4] = {32, VK_PIPELINE_CACHE_HEADER_VERSION_ONE, vendor, device};
  std::memcpy(data.data(), words, sizeof(words));
  std::memcpy(data.data() + 16, uuid.data(), 16);
  return data;
}

}  // namespace

TEST_CASE("a pipeline cache is used only on its own device and driver") {
  DeviceCaps caps;
  caps.vendorId = 0x10DE;
  caps.deviceId = 0x2D04;
  caps.pipelineCacheUuid = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  CHECK(pipelineCacheMatches(header(0x10DE, 0x2D04, caps.pipelineCacheUuid), caps));

  auto newDriver = caps.pipelineCacheUuid;
  newDriver[0] = 99;
  CHECK_FALSE(pipelineCacheMatches(header(0x10DE, 0x2D04, newDriver), caps));
  CHECK_FALSE(pipelineCacheMatches(header(0x5143, 0x2D04, caps.pipelineCacheUuid), caps));  // another vendor
  CHECK_FALSE(pipelineCacheMatches(std::vector<uint8_t>(10), caps));                       // too short
  CHECK(pipelineCacheFile("dir", caps).filename() == "pipelines-10de-2d04.bin");
}
