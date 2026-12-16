#include "engine/render/field_lights.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <utility>

#include "engine/gpu.h"

namespace bxbe {

// Every tier: the draws declare the binding.
bool FieldLights::create(Gpu& gpu, VkDescriptorSet drawSet) {
  gpu_ = &gpu;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = sizeof(float) * 4 * (1 + 3 * kSlots);
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateBuffer(gpu.allocator, &bi, &ai, &buffer_, &memory_, nullptr) != VK_SUCCESS) return false;
  const VkDescriptorBufferInfo info{buffer_, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.dstSet = drawSet;
  w.dstBinding = 24;
  w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  w.pBufferInfo = &info;
  vkUpdateDescriptorSets(gpu.device, 1, &w, 0, nullptr);
  revision_ = UINT64_MAX;
  list_.clear();
  seen_.clear();
  at_ = -1;
  return true;
}

void FieldLights::destroy() {
  if (buffer_) vmaDestroyBuffer(gpu_->allocator, buffer_, memory_);
  buffer_ = VK_NULL_HANDLE, memory_ = VK_NULL_HANDLE;
}

bool FieldLights::record(VkCommandBuffer cmd, const Lights* lights, bool on, const Vec3& at, float strength,
                         uint64_t fieldChanges) {
  if (!buffer_) return false;
  const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  const bool first = at_ < 0;
  const double step = first ? 1.0 : std::min(now - at_, 0.1) / kFade;
  at_ = now;
  const uint64_t revision = lights ? lights->revision() : 0;
  const bool easing = std::any_of(list_.begin(), list_.end(), [](const Entry& f) { return f.weight < 1; });
  if (!first && revision == revision_ && strength == strength_ && !easing &&
      fieldChanges == changes_) {
    return false;
  }
  // Those that give the player (else the camera) most: their brightness over (1 + (d / reach)^2).
  std::vector<std::pair<double, Entry>> scored;
  if (on && lights) {
    const Light* carried = lights->carried();
    for (const Light& l : lights->all()) {
      Entry f;
      f.key = &l == carried ? std::string("carried")
                            : l.grid        ? std::format("grid {} {} {}", (*l.grid)[0], (*l.grid)[1], (*l.grid)[2])
                            : std::format("{} {} {} {}", l.kind, l.tile.x, l.tile.y, l.tile.z);
      f.light = l;
      const Vec3 d = l.at - at;
      const double r = std::max(l.reachMetres(), 1e-3);
      const double score = (0.2126 * l.colour.x + 0.7152 * l.colour.y + 0.0722 * l.colour.z) / (1 + (d.x * d.x + d.y * d.y + d.z * d.z) / (r * r));
      scored.emplace_back(score, std::move(f));
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  }
  // A light lit (new, among the most) shows at once, one put out goes at
  // once; only those joining or leaving the most fade.
  std::vector<Entry> next;
  for (size_t i = 0; i < scored.size(); ++i) {
    Entry& f = scored[i].second;
    const auto was = std::find_if(list_.begin(), list_.end(), [&](const Entry& o) { return o.key == f.key; });
    const bool known = was != list_.end() || seen_.contains(f.key);
    const double w = was != list_.end() ? was->weight : 0.0;
    if (was != list_.end()) f.lane = was->lane, f.marched = was->marched, f.marchedRadius = was->marchedRadius;
    f.weight = i < kMax ? (known ? std::min(w + step, 1.0) : 1.0) : w - step;
    if (f.weight > 0) next.push_back(std::move(f));
  }
  seen_.clear();
  for (const auto& [score, f] : scored) seen_.insert(f.key);
  std::stable_sort(next.begin(), next.end(), [](const Entry& a, const Entry& b) { return a.weight > b.weight; });
  if (next.size() > kSlots) next.resize(kSlots);
  // The texel cache's lanes: the first of the list keep theirs or take a
  // free one; a lane's generation moves on (once a frame at most) when its
  // light is new to it or has moved, and every lane's when the field changed.
  std::array<bool, kLanes> taken{}, moved{};
  const auto moveOn = [&](int lane) {
    if (std::exchange(moved[lane], true)) return;
    uint8_t& g = generation_[lane];
    g = g == 255 ? 1 : g + 1;  // 0 is a texel's "none kept"
  };
  const size_t laned = std::min<size_t>(next.size(), kLanes);
  for (size_t i = laned; i < next.size(); ++i) next[i].lane = -1;
  for (size_t i = 0; i < laned; ++i) {
    if (next[i].lane >= 0) taken[next[i].lane] = true;
  }
  for (size_t i = 0; i < laned; ++i) {
    Entry& f = next[i];
    const Vec3 d = f.light.at - f.marched;
    const double far = f.key == "carried" ? kCarriedStep : 1e-4;
    if (f.lane < 0) {
      f.lane = static_cast<int>(std::find(taken.begin(), taken.end(), false) - taken.begin());
      taken[f.lane] = true;
    } else if (d.x * d.x + d.y * d.y + d.z * d.z < far * far && f.light.radius == f.marchedRadius) {
      continue;
    }
    moveOn(f.lane);
    f.marched = f.light.at;
    f.marchedRadius = f.light.radius;
  }
  if (fieldChanges != changes_) {
    for (int lane = 0; lane < kLanes; ++lane) moveOn(lane);
  }
  list_ = std::move(next);
  revision_ = revision;
  strength_ = strength;
  changes_ = fieldChanges;
  std::vector<float> data(4 * (1 + 3 * list_.size()), 0.0f);
  data[0] = static_cast<float>(list_.size());
  data[1] = strength;
  for (size_t i = 0; i < list_.size(); ++i) {
    const Light& l = list_[i].light;
    const float w = static_cast<float>(list_[i].weight);
    float* a = &data[4 * (1 + 3 * i)];
    a[0] = static_cast<float>(l.at.x), a[1] = static_cast<float>(l.at.y), a[2] = static_cast<float>(l.at.z);
    a[3] = static_cast<float>(l.radius);
    a[4] = static_cast<float>(l.colour.x) * w, a[5] = static_cast<float>(l.colour.y) * w, a[6] = static_cast<float>(l.colour.z) * w;
    a[7] = static_cast<float>(l.reachMetres());
    const int lane = list_[i].lane;
    a[8] = static_cast<float>(lane);
    a[9] = lane >= 0 ? static_cast<float>(generation_[lane]) : 0.0f;
  }
  // GI's entries keep the sum of every light but the carried one (taken
  // fresh, texelgi.slang): its stamp moves on when any of the rest changes
  // (FNV-1a over their where, radius, colour and reach), the strength or the field.
  uint64_t hash = 1469598103934665603ull;
  const auto mix = [&](const void* p, size_t n) {
    for (size_t k = 0; k < n; ++k) hash = (hash ^ static_cast<const uint8_t*>(p)[k]) * 1099511628211ull;
  };
  int carriedAt = -1;
  for (size_t i = 0; i < list_.size(); ++i) {
    if (list_[i].key == "carried") {
      carriedAt = static_cast<int>(i);
      continue;
    }
    mix(&data[4 * (1 + 3 * i)], 8 * sizeof(float));
  }
  mix(&strength, sizeof(strength));
  mix(&fieldChanges, sizeof(fieldChanges));
  if (hash != staticHash_) staticHash_ = hash, ++stamp_;
  data[2] = static_cast<float>(stamp_ % 65535 + 1);  // 1-65535: GI's entries keep their lights' sum while it holds
  data[3] = static_cast<float>(carriedAt + 1);
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = buffer_;
  b.size = VK_WHOLE_SIZE;
  b.srcAccessMask = 0;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd,
                       VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
  vkCmdUpdateBuffer(cmd, buffer_, 0, data.size() * sizeof(float), data.data());
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       0, 0, nullptr, 1, &b, 0, nullptr);
  ++uploads_;
  return true;
}

}  // namespace bxbe
