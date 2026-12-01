// SPDX-License-Identifier: GPL-3.0-or-later
// ReXGlue (2026-11-30): see lsfg_dispatch.h.

#include "lsfg_dispatch.h"

#include <rex/ui/vulkan/device.h>
#include <rex/ui/vulkan/instance.h>

namespace lsfg {

PFN_vkGetPhysicalDeviceFormatProperties vkGetPhysicalDeviceFormatProperties = nullptr;
PFN_vkCreateSampler vkCreateSampler = nullptr;
PFN_vkDestroySampler vkDestroySampler = nullptr;
PFN_vkCreateShaderModule vkCreateShaderModule = nullptr;
PFN_vkDestroyShaderModule vkDestroyShaderModule = nullptr;
PFN_vkCreatePipelineLayout vkCreatePipelineLayout = nullptr;
PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = nullptr;
PFN_vkCreateImageView vkCreateImageView = nullptr;
PFN_vkDestroyImageView vkDestroyImageView = nullptr;
PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout = nullptr;
PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout = nullptr;
PFN_vkCreateDescriptorPool vkCreateDescriptorPool = nullptr;
PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool = nullptr;
PFN_vkCreateComputePipelines vkCreateComputePipelines = nullptr;
PFN_vkDestroyPipeline vkDestroyPipeline = nullptr;
PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets = nullptr;
PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = nullptr;
PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier = nullptr;
PFN_vkCmdDispatch vkCmdDispatch = nullptr;
PFN_vkCmdClearColorImage vkCmdClearColorImage = nullptr;
PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = nullptr;

void SetDispatch(const rex::ui::vulkan::VulkanDevice* device) {
  const auto& ifn = device->vulkan_instance()->functions();
  const auto& dfn = device->functions();
  vkGetPhysicalDeviceFormatProperties = ifn.vkGetPhysicalDeviceFormatProperties;
  vkCreateSampler = dfn.vkCreateSampler;
  vkDestroySampler = dfn.vkDestroySampler;
  vkCreateShaderModule = dfn.vkCreateShaderModule;
  vkDestroyShaderModule = dfn.vkDestroyShaderModule;
  vkCreatePipelineLayout = dfn.vkCreatePipelineLayout;
  vkDestroyPipelineLayout = dfn.vkDestroyPipelineLayout;
  vkCreateImageView = dfn.vkCreateImageView;
  vkDestroyImageView = dfn.vkDestroyImageView;
  vkCreateDescriptorSetLayout = dfn.vkCreateDescriptorSetLayout;
  vkDestroyDescriptorSetLayout = dfn.vkDestroyDescriptorSetLayout;
  vkCreateDescriptorPool = dfn.vkCreateDescriptorPool;
  vkDestroyDescriptorPool = dfn.vkDestroyDescriptorPool;
  vkCreateComputePipelines = dfn.vkCreateComputePipelines;
  vkDestroyPipeline = dfn.vkDestroyPipeline;
  vkAllocateDescriptorSets = dfn.vkAllocateDescriptorSets;
  vkUpdateDescriptorSets = dfn.vkUpdateDescriptorSets;
  vkCmdPipelineBarrier = dfn.vkCmdPipelineBarrier;
  vkCmdDispatch = dfn.vkCmdDispatch;
  vkCmdClearColorImage = dfn.vkCmdClearColorImage;
  vkCmdBindPipeline = dfn.vkCmdBindPipeline;
  vkCmdBindDescriptorSets = dfn.vkCmdBindDescriptorSets;
}

}  // namespace lsfg
