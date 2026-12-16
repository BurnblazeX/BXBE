#include "engine/render/set_copies.h"

namespace bxbe {

bool DescriptorCopies::add(VkDevice device, VkDescriptorPool pool, VkDescriptorSetLayout layout, VkDescriptorSet master,
                           const VkDescriptorSetLayoutBinding* bindings, uint32_t count) {
  device_ = device;
  Copies c;
  std::array<VkDescriptorSetLayout, kCopies> layouts;
  layouts.fill(layout);
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = pool;
  da.descriptorSetCount = kCopies;
  da.pSetLayouts = layouts.data();
  if (vkAllocateDescriptorSets(device, &da, c.copy.data()) != VK_SUCCESS) return false;
  for (uint32_t i = 0; i < count; ++i) c.bindings.emplace_back(bindings[i].binding, bindings[i].descriptorCount);
  copies_[master] = std::move(c);
  return true;
}

VkDescriptorSet DescriptorCopies::bound(VkDescriptorSet master) {
  const auto it = copies_.find(master);
  if (it == copies_.end()) return master;
  Copies& c = it->second;
  const VkDescriptorSet copy = c.copy[job_ ? kFrames : frame_ % kFrames];
  uint64_t& syncedAt = job_ ? c.jobAt : c.syncedAt;
  const uint64_t now = job_ ? jobs_ : frame_;
  if (syncedAt != now) {
    syncedAt = now;
    std::vector<VkCopyDescriptorSet> copies;
    copies.reserve(c.bindings.size());
    for (const auto& [binding, count] : c.bindings) {
      VkCopyDescriptorSet cp{VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET};
      cp.srcSet = master;
      cp.srcBinding = binding;
      cp.dstSet = copy;
      cp.dstBinding = binding;
      cp.descriptorCount = count;
      copies.push_back(cp);
    }
    vkUpdateDescriptorSets(device_, 0, nullptr, static_cast<uint32_t>(copies.size()), copies.data());
    for (const Swap& s : swaps_) {
      if (!job_ || s.master != master || !s.buffer) continue;
      const VkDescriptorBufferInfo info{s.buffer, 0, VK_WHOLE_SIZE};
      VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      w.dstSet = copy, w.dstBinding = s.binding, w.descriptorCount = 1;
      w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, w.pBufferInfo = &info;
      vkUpdateDescriptorSets(device_, 1, &w, 0, nullptr);
    }
  }
  return copy;
}

}  // namespace bxbe
