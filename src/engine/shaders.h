#pragma once

// --- Shaders: Slang, compiled to SPIR-V offline (plan §0, §9) ---
//
// CMake compiles every entry in shaders/ with the Vulkan SDK's slangc at build
// time; the program loads the .spv files and never compiles at launch. Dev
// builds can also recompile at run time: the library watches the sources and
// rebuilds what changed (the shader_watch cvar), and `reload` rebuilds all.
// A shader that fails to compile keeps its last good version.
//
// Shaders target SPIR-V 1.3 (Vulkan 1.1) with no optional capabilities: give
// storage images a format, use SV_VulkanVertexID, and keep debug info off.
// An entry marked `a` in the list also builds a Tier A twin, <name>.a.spv:
// TIER_A defined, SPIR-V 1.4 with ray queries (plan §2.3). A device with ray
// queries loads the twins, and module(name) hands it the twin in its place.
#include <volk.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace bxbe {

struct ShaderEntry {
  std::string name;    // its .spv is <name>.spv: "output.frag"
  std::string source;  // in the shader folder: "output.slang"
  std::string entry;   // "fsMain"
  VkShaderStageFlagBits stage;
  bool tierA = false;  // the Tier A twin: <name> ends ".a"
};

// shaders/shaders.list: one "name source entry stage [a]" a line, '#' comments;
// `a` adds the Tier A twin after it.
// CMake builds from it and copies it next to the .spv files.
std::vector<ShaderEntry> parseShaderList(std::string_view text, std::string* error = nullptr);
std::vector<ShaderEntry> readShaderList(const std::filesystem::path& file, std::string* error = nullptr);

// slangc's arguments for one entry, the same at build time and run time.
std::vector<std::string> slangcArgs(const ShaderEntry& entry, const std::filesystem::path& sourceDir,
                                    const std::filesystem::path& output);

class ShaderLibrary {
 public:
  struct Paths {
    std::filesystem::path spirvDir;   // the built .spv files
    std::filesystem::path sourceDir;  // empty: no recompiling (shipped builds)
    std::filesystem::path slangc;
  };

  // rayQuery: the device has ray queries (Tier A): the twins are loaded and
  // module() prefers them; else they're left out.
  bool init(VkDevice device, Paths paths, std::vector<ShaderEntry> entries, bool rayQuery = false);
  void destroy();

  // The entry's module (its Tier A twin's when loaded and on).
  VkShaderModule module(std::string_view name) const;
  // Whether module() hands out the Tier A twins (module `rt`; on by
  // default): a change moves generation() on, so the pipelines are rebuilt.
  void setTwins(bool on) {
    if (rayQuery_ && on != twins_) {
      twins_ = on;
      ++generation_;
    }
  }
  // Moves generation() on: the pipelines are rebuilt (a specialization changed).
  void touch() { ++generation_; }
  // Counts up whenever a module is replaced, so passes know to rebuild.
  uint64_t generation() const { return generation_; }

  bool canRecompile() const { return !paths_.sourceDir.empty(); }
  // Checks the sources (at most twice a second) and recompiles what changed.
  void poll();
  // Recompiles every entry; false if any failed.
  bool reloadAll();

 private:
  struct Loaded {
    ShaderEntry entry;
    VkShaderModule module = VK_NULL_HANDLE;
  };
  bool load(Loaded& l, const std::filesystem::path& spv);
  bool compile(Loaded& l);
  void snapshotTimes();

  VkDevice device_ = VK_NULL_HANDLE;
  bool rayQuery_ = false;
  bool twins_ = true;
  Paths paths_;
  std::vector<Loaded> shaders_;
  uint64_t generation_ = 0;
  uint64_t lastPollMs_ = 0;
  std::vector<std::pair<std::filesystem::path, std::filesystem::file_time_type>> times_;
};

}  // namespace bxbe
