#include "engine/shaders.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <fstream>
#include <format>
#include <set>
#include <sstream>

#include "engine/log.h"

namespace bxbe {
namespace fs = std::filesystem;
namespace {

const char* stageName(VkShaderStageFlagBits stage) {
  switch (stage) {
    case VK_SHADER_STAGE_VERTEX_BIT: return "vertex";
    case VK_SHADER_STAGE_FRAGMENT_BIT: return "fragment";
    default: return "compute";
  }
}

constexpr uint64_t kPollMs = 500;

}  // namespace

std::vector<ShaderEntry> parseShaderList(std::string_view text, std::string* error) {
  std::vector<ShaderEntry> out;
  std::istringstream lines{std::string(text)};
  std::string line;
  int number = 0;
  while (std::getline(lines, line)) {
    ++number;
    const size_t hash = line.find('#');
    if (hash != std::string::npos) line.resize(hash);
    std::istringstream words(line);
    std::string name, source, entry, stage;
    if (!(words >> name)) continue;  // blank or a comment
    std::string variant, extra;
    if (!(words >> source >> entry >> stage) || ((words >> variant) && variant != "a") || (words >> extra)) {
      if (error) *error = std::format("line {}: wants \"name source entry stage [a]\"", number);
      return {};
    }
    VkShaderStageFlagBits bit;
    if (stage == "compute") {
      bit = VK_SHADER_STAGE_COMPUTE_BIT;
    } else if (stage == "vertex") {
      bit = VK_SHADER_STAGE_VERTEX_BIT;
    } else if (stage == "fragment") {
      bit = VK_SHADER_STAGE_FRAGMENT_BIT;
    } else {
      if (error) *error = std::format("line {}: no stage \"{}\" (compute, vertex or fragment)", number, stage);
      return {};
    }
    out.push_back({name, source, entry, bit});
    if (variant == "a") out.push_back({name + ".a", source, entry, bit, true});
  }
  return out;
}

std::vector<ShaderEntry> readShaderList(const fs::path& file, std::string* error) {
  std::ifstream in(file);
  if (!in) {
    if (error) *error = std::format("can't read {}", file.string());
    return {};
  }
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  return parseShaderList(text, error);
}

std::vector<std::string> slangcArgs(const ShaderEntry& e, const fs::path& sourceDir, const fs::path& output) {
  std::vector<std::string> args = {(sourceDir / e.source).string(),
                                   "-target", "spirv",
                                   "-profile", e.tierA ? "spirv_1_4" : "spirv_1_3",
                                   "-entry", e.entry,
                                   "-stage", stageName(e.stage),
                                   "-I", sourceDir.string(),
                                   "-o", output.string()};
  if (e.tierA) args.insert(args.end(), {"-capability", "spvRayQueryKHR", "-DTIER_A=1"});
  return args;
}

bool ShaderLibrary::init(VkDevice device, Paths paths, std::vector<ShaderEntry> entries, bool rayQuery) {
  device_ = device;
  rayQuery_ = rayQuery;
  paths_ = std::move(paths);
  shaders_.clear();
  bool ok = true;
  for (ShaderEntry& e : entries) {
    if (e.tierA && !rayQuery) continue;  // a device without ray queries can't make its module
    Loaded l;
    l.entry = std::move(e);
    ok = load(l, paths_.spirvDir / (l.entry.name + ".spv")) && ok;
    shaders_.push_back(std::move(l));
  }
  snapshotTimes();
  if (canRecompile()) log::info("shaders: watching {} (shader_watch, reload)", paths_.sourceDir.string());
  return ok;
}

void ShaderLibrary::destroy() {
  for (Loaded& l : shaders_) {
    if (l.module) vkDestroyShaderModule(device_, l.module, nullptr);
    l.module = VK_NULL_HANDLE;
  }
  shaders_.clear();
}

VkShaderModule ShaderLibrary::module(std::string_view name) const {
  if (rayQuery_ && twins_) {
    const std::string twin = std::string(name) + ".a";
    for (const Loaded& l : shaders_) {
      if (l.entry.name == twin) return l.module;
    }
  }
  for (const Loaded& l : shaders_) {
    if (l.entry.name == name) return l.module;
  }
  return VK_NULL_HANDLE;
}

bool ShaderLibrary::load(Loaded& l, const fs::path& spv) {
  std::ifstream in(spv, std::ios::binary | std::ios::ate);
  if (!in) {
    log::error("shader {}: can't read {}", l.entry.name, spv.string());
    return false;
  }
  const auto size = static_cast<size_t>(in.tellg());
  if (size == 0 || size % 4 != 0) {
    log::error("shader {}: {} isn't SPIR-V", l.entry.name, spv.string());
    return false;
  }
  std::vector<uint32_t> code(size / 4);
  in.seekg(0);
  in.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(size));

  VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  info.codeSize = size;
  info.pCode = code.data();
  VkShaderModule module = VK_NULL_HANDLE;
  if (vkCreateShaderModule(device_, &info, nullptr, &module) != VK_SUCCESS) {
    log::error("shader {}: vkCreateShaderModule failed", l.entry.name);
    return false;
  }
  // The caller rebuilds its pipelines before the next frame records; a
  // pipeline doesn't need its modules once it's made.
  if (l.module) vkDestroyShaderModule(device_, l.module, nullptr);
  l.module = module;
  return true;
}

bool ShaderLibrary::compile(Loaded& l) {
  const fs::path out = paths_.spirvDir / (l.entry.name + ".spv");
  const fs::path tmp = paths_.spirvDir / (l.entry.name + ".spv.new");
  const std::vector<std::string> args = slangcArgs(l.entry, paths_.sourceDir, tmp);
  std::vector<const char*> argv;
  const std::string slangc = paths_.slangc.string();
  argv.push_back(slangc.c_str());
  for (const std::string& a : args) argv.push_back(a.c_str());
  argv.push_back(nullptr);

  SDL_PropertiesID props = SDL_CreateProperties();
  SDL_SetPointerProperty(props, SDL_PROP_PROCESS_CREATE_ARGS_POINTER, argv.data());
  SDL_SetNumberProperty(props, SDL_PROP_PROCESS_CREATE_STDOUT_NUMBER, SDL_PROCESS_STDIO_APP);
  SDL_SetBooleanProperty(props, SDL_PROP_PROCESS_CREATE_STDERR_TO_STDOUT_BOOLEAN, true);
  SDL_Process* process = SDL_CreateProcessWithProperties(props);
  SDL_DestroyProperties(props);
  if (!process) {
    log::error("shader {}: can't run slangc: {}", l.entry.name, SDL_GetError());
    return false;
  }
  size_t size = 0;
  int exitCode = -1;
  char* output = static_cast<char*>(SDL_ReadProcess(process, &size, &exitCode));
  SDL_DestroyProcess(process);
  std::string text = output ? std::string(output, size) : std::string();
  SDL_free(output);

  if (exitCode != 0) {
    log::warn("shader {}: {} didn't compile; keeping the last good version", l.entry.name, l.entry.source);
    size_t start = 0;
    while (start < text.size()) {
      size_t end = text.find('\n', start);
      if (end == std::string::npos) end = text.size();
      std::string line = text.substr(start, end - start);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (!line.empty()) log::warn("  {}", line);
      start = end + 1;
    }
    std::error_code ec;
    fs::remove(tmp, ec);
    return false;
  }
  if (!load(l, tmp)) return false;
  std::error_code ec;
  fs::rename(tmp, out, ec);  // the next launch starts from it too
  log::info("shader {}: recompiled", l.entry.name);
  return true;
}

void ShaderLibrary::snapshotTimes() {
  times_.clear();
  if (!canRecompile()) return;
  std::error_code ec;
  for (const auto& f : fs::directory_iterator(paths_.sourceDir, ec)) {
    if (f.path().extension() == ".slang") times_.emplace_back(f.path(), fs::last_write_time(f.path(), ec));
  }
}

void ShaderLibrary::poll() {
  if (!canRecompile()) return;
  const uint64_t now = SDL_GetTicks();
  if (now - lastPollMs_ < kPollMs) return;
  lastPollMs_ = now;

  auto before = times_;
  snapshotTimes();
  std::set<std::string> changed;
  for (const auto& [path, time] : times_) {
    auto it = std::find_if(before.begin(), before.end(), [&](const auto& b) { return b.first == path; });
    if (it == before.end() || it->second != time) changed.insert(path.filename().string());
  }
  if (changed.empty()) return;

  // A file no entry names is a module others import: rebuild everything.
  const bool all = std::any_of(changed.begin(), changed.end(), [&](const std::string& f) {
    return std::none_of(shaders_.begin(), shaders_.end(), [&](const Loaded& l) { return l.entry.source == f; });
  });
  bool any = false;
  for (Loaded& l : shaders_) {
    if (all || changed.contains(l.entry.source)) any = compile(l) || any;
  }
  if (any) ++generation_;
}

bool ShaderLibrary::reloadAll() {
  if (!canRecompile()) {
    log::warn("shaders: this build can't recompile (no source folder or slangc)");
    return false;
  }
  bool ok = true, any = false;
  for (Loaded& l : shaders_) {
    const bool done = compile(l);
    ok = ok && done;
    any = any || done;
  }
  if (any) ++generation_;
  snapshotTimes();
  return ok;
}

}  // namespace bxbe
