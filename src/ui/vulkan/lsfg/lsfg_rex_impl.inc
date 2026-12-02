// SPDX-License-Identifier: GPL-3.0-or-later
// ReXGlue (2026-12-01): lsfg_rex.h's Create for one shader set. Included by
// lsfg_rex_performance.cpp and lsfg_quality/lsfg_rex_quality.cpp after their
// own folder's lossless_dll.h, lsfg_backend.h and lsfg_dispatch.h, with
// LSFG_REX_CREATE naming the function. `lsfg` is that folder's namespace.

#include <rex/logging.h>
#include <rex/ui/vulkan/device.h>

namespace rex::ui::vulkan::lsfg_rex {
namespace {

class Impl final : public Backend {
 public:
  ::lsfg::Backend backend;
  VkImage FrameImage() const override { return backend.FrameImage(); }
  bool Record(VkCommandBuffer command_buffer) override { return backend.Record(command_buffer); }
  VkImage OutputImage() const override { return backend.OutputImage(); }
  std::string Notes() const override { return backend.Notes(); }
};

struct Modules {
  bool tried = false;
  bool ok = false;
  std::string error;
  ::lsfg::ShaderModules modules;
};

}  // namespace

std::unique_ptr<Backend> LSFG_REX_CREATE(const VulkanDevice* device, VmaAllocator allocator,
                                         const std::string& dll_path, uint32_t width,
                                         uint32_t height, VkFormat frame_format,
                                         float flow_scale, std::string& error) {
  ::lsfg::SetDispatch(device);
  static Modules modules;
  if (!modules.tried) {
    modules.tried = true;
    uint64_t size = 0;
    const ::lsfg::LosslessStatus status = ::lsfg::LoadShaderModules(dll_path, modules.modules, &size);
    modules.ok = status == ::lsfg::LosslessStatus::Ok;
    if (modules.ok) {
      REXLOG_INFO("[lsfg] {} ({} bytes): {} shaders for the {} set", dll_path, size,
                  modules.modules.size(), LSFG_REX_SET_NAME);
    } else {
      modules.error = std::string(::lsfg::LosslessStatusText(status));
      modules.modules.clear();
    }
  }
  if (!modules.ok) {
    error = dll_path + ": " + modules.error;
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  if (!impl->backend.Create(device->physical_device(), device->device(), allocator,
                            modules.modules, width, height, frame_format, flow_scale, error)) {
    return nullptr;
  }
  return impl;
}

}  // namespace rex::ui::vulkan::lsfg_rex
