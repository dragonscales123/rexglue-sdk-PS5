// SPDX-License-Identifier: GPL-3.0-or-later
// ReXGlue (2026-12-01): the presenter's view of the LSFG chain, free of the
// chain's own types, so that the performance set (lsfg/, namespace lsfg) and
// LSFG 3.1's quality set (lsfg_quality/, the same sources patched by
// ps5-mvfg's patch_lsfg_quality.py and built with -Dlsfg=lsfg_quality) can both
// be linked and picked at run time.

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include <rex/ui/vulkan/mem_alloc.h>

namespace rex::ui::vulkan {
class VulkanDevice;
}

namespace rex::ui::vulkan::lsfg_rex {

class Backend {
 public:
  virtual ~Backend() = default;
  // The chain's input for the next frame (draw into it, then GENERAL).
  virtual VkImage FrameImage() const = 0;
  // Records the passes; true when OutputImage() (R8G8B8A8, GENERAL) holds the
  // frame halfway between the last two.
  virtual bool Record(VkCommandBuffer command_buffer) = 0;
  virtual VkImage OutputImage() const = 0;
  virtual std::string Notes() const = 0;
};

// The DLL's shaders for each set are read once (the first call). nullptr, with
// `error`, when the shaders or the chain can't be had.
std::unique_ptr<Backend> CreatePerformance(const VulkanDevice* device, VmaAllocator allocator,
                                           const std::string& dll_path, uint32_t width,
                                           uint32_t height, VkFormat frame_format,
                                           float flow_scale, std::string& error);
std::unique_ptr<Backend> CreateQuality(const VulkanDevice* device, VmaAllocator allocator,
                                       const std::string& dll_path, uint32_t width,
                                       uint32_t height, VkFormat frame_format, float flow_scale,
                                       std::string& error);

// Lossless.dll in `folder`, in any case.
std::string FindLosslessDll(const std::string& folder);

}  // namespace rex::ui::vulkan::lsfg_rex
