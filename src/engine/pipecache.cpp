#include "engine/pipecache.h"

#include <cstring>
#include <format>
#include <fstream>
#include <vector>

#include "engine/log.h"

namespace bxbe {

bool pipelineCacheMatches(std::span<const uint8_t> data, const DeviceCaps& caps) {
  // The header every driver writes: size, version, vendor, device, UUID.
  constexpr size_t kHeader = 4 * sizeof(uint32_t) + VK_UUID_SIZE;
  if (data.size() < kHeader) return false;
  uint32_t words[4];
  std::memcpy(words, data.data(), sizeof(words));
  const auto [headerSize, version, vendor, device] = words;
  return headerSize >= kHeader && version == VK_PIPELINE_CACHE_HEADER_VERSION_ONE && vendor == caps.vendorId &&
         device == caps.deviceId &&
         std::memcmp(data.data() + 4 * sizeof(uint32_t), caps.pipelineCacheUuid.data(), VK_UUID_SIZE) == 0;
}

std::filesystem::path pipelineCacheFile(const std::filesystem::path& dir, const DeviceCaps& caps) {
  return dir / std::format("pipelines-{:04x}-{:04x}.bin", caps.vendorId, caps.deviceId);
}

// The cache keeps every pipeline a run ever built (each hot reload, quality
// level, world scale and Tier A's twins) and a save writes them all back, so
// it only grows: at 594 MB its load aborted the program on start (the copies
// of it ran a machine short of memory). Past this a cache is dropped and
// started fresh; the driver's own cache keeps the rebuild quick.
constexpr uintmax_t kMaxCacheBytes = 256ull << 20;

bool PipelineCache::create(VkDevice device, const DeviceCaps& caps, std::filesystem::path file) {
  device_ = device;
  file_ = std::move(file);
  std::vector<uint8_t> data;
  std::error_code ec;
  const uintmax_t bytes = std::filesystem::file_size(file_, ec);
  if (!ec && bytes > kMaxCacheBytes) {
    log::info("pipeline cache: {} is {} MB, over {} MB; starting fresh", file_.filename().string(), bytes >> 20,
              kMaxCacheBytes >> 20);
  } else if (std::ifstream in(file_, std::ios::binary); !ec && in) {
    data.resize(static_cast<size_t>(bytes));
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes));
    if (!in) data.clear();
  }
  const bool usable = !data.empty() && pipelineCacheMatches(data, caps);
  if (!data.empty() && !usable) log::info("pipeline cache: {} is from another driver; starting fresh", file_.string());

  VkPipelineCacheCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  info.initialDataSize = usable ? data.size() : 0;
  info.pInitialData = usable ? data.data() : nullptr;
  if (vkCreatePipelineCache(device_, &info, nullptr, &cache_) != VK_SUCCESS) {
    log::warn("pipeline cache: couldn't create one; pipelines will build without it");
    cache_ = VK_NULL_HANDLE;
    return false;
  }
  warm_ = usable;
  if (usable) log::info("pipeline cache: {} KB from {}", data.size() / 1024, file_.filename().string());
  return true;
}

void PipelineCache::save() const {
  if (!cache_) return;
  size_t size = 0;
  if (vkGetPipelineCacheData(device_, cache_, &size, nullptr) != VK_SUCCESS || size == 0) return;
  std::vector<uint8_t> data(size);
  if (vkGetPipelineCacheData(device_, cache_, &size, data.data()) != VK_SUCCESS) return;
  const auto tmp = std::filesystem::path(file_).concat(".new");
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(size));
    if (!out) return;
  }
  std::error_code ec;
  std::filesystem::rename(tmp, file_, ec);
}

void PipelineCache::destroy() {
  if (cache_) vkDestroyPipelineCache(device_, cache_, nullptr);
  cache_ = VK_NULL_HANDLE;
}

}  // namespace bxbe
