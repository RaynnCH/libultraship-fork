//
//  gfx_vulkan.cpp
//  libultraship
//
//  Vulkan rendering backend for Fast3D, architecturally mirroring the Metal
//  backend: per-framebuffer command buffers recorded during the frame and
//  submitted in framebuffer order at EndFrame, with the swapchain (fb 0) last.
//
//  Adapted for the Android fork (branch android-vulkan, based on
//  kenix3/libultraship da6daf1a) from the SDL2 variant in
//  damiantw/PS5_Shipwright (ps5/patches/libultraship.patch, MIT per that
//  project's LICENSING.md), derived from KiritoDv's libultraship Vulkan
//  backend (PR #1265) via griches/PS5_Ghostship. Changes for this fork:
//   - the GPU vertex pipeline stack is removed (no matrix palette, no
//     combiner/lighting/transform uniforms, no mip/LOD, no palette
//     textures, no volk, no console code); the backend implements the
//     pin's CPU-transform contract with the OpenGL backend's vertex layout
//     and uniforms (see shaders/vulkan/default.shader.glsl),
//   - blend state follows SetUseAlpha like the OpenGL backend,
//   - SPIR-V and pipeline caches live in <app>/cache/vulkan, keyed by
//     shader source hash and GPU vendor/device/driver,
//   - Android surface lifecycle: background destroys surface+swapchain,
//     foreground recreates them; nothing is presented without a surface.
//  Interpreter, GLES backend and the OpenGL template are untouched, so the
//  OpenGL ES path is unchanged and remains the default.

//  Simplifications relative to a "maximally optimal" Vulkan renderer, chosen
//  for correctness and portability (MoltenVK included):
//   - every image lives in VK_IMAGE_LAYOUT_GENERAL (except the swapchain image,
//     which transitions to PRESENT_SRC at the end of the screen command buffer),
//   - render passes always LOAD/STORE; clears go through vkCmdClearAttachments,
//   - pipelines are created lazily per (shader, depth/cull/msaa state) combo,
//   - per-draw constants live in a per-frame host-visible ring bound once as a
//     descriptor set with dynamic offsets.
//
#ifdef ENABLE_VULKAN

#include "fast/backends/gfx_vulkan.h"


#include <vector>
#include <mutex>
#include <set>
#include <algorithm>
#include <cstring>

#include <SDL2/SDL.h>
#include <SDL2/SDL_vulkan.h>
#include <shaderc/shaderc.hpp>
#include <spdlog/spdlog.h>
#include <prism/processor.h>

#include <imgui_impl_vulkan.h>

#include "libultraship/libultra/abi.h"
#include "ship/Context.h"
#include "ship/config/ConsoleVariable.h"
#include "ship/resource/ResourceManager.h"
#include "ship/resource/factory/ShaderFactory.h"
#include <sstream>
#include <filesystem>
#include <cstdio>

// Vulkan is loaded dynamically (dlopen/dlsym), never linked: a direct
// DT_NEEDED on libvulkan.so would make the whole game library fail to
// load on a device with a broken/missing Vulkan loader, taking the
// OpenGL ES path down with it before any logging exists.
#include <dlfcn.h>
namespace {
PFN_vkAcquireNextImageKHR vkAcquireNextImageKHR = nullptr;
PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = nullptr;
PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets = nullptr;
PFN_vkAllocateMemory vkAllocateMemory = nullptr;
PFN_vkBeginCommandBuffer vkBeginCommandBuffer = nullptr;
PFN_vkBindBufferMemory vkBindBufferMemory = nullptr;
PFN_vkBindImageMemory vkBindImageMemory = nullptr;
PFN_vkCmdBeginRenderPass vkCmdBeginRenderPass = nullptr;
PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = nullptr;
PFN_vkCmdBindIndexBuffer vkCmdBindIndexBuffer = nullptr;
PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
PFN_vkCmdBindVertexBuffers vkCmdBindVertexBuffers = nullptr;
PFN_vkCmdBlitImage vkCmdBlitImage = nullptr;
PFN_vkCmdClearAttachments vkCmdClearAttachments = nullptr;
PFN_vkCmdClearColorImage vkCmdClearColorImage = nullptr;
PFN_vkCmdCopyBufferToImage vkCmdCopyBufferToImage = nullptr;
PFN_vkCmdCopyImage vkCmdCopyImage = nullptr;
PFN_vkCmdCopyImageToBuffer vkCmdCopyImageToBuffer = nullptr;
PFN_vkCmdDraw vkCmdDraw = nullptr;
PFN_vkCmdDrawIndexed vkCmdDrawIndexed = nullptr;
PFN_vkCmdEndRenderPass vkCmdEndRenderPass = nullptr;
PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier = nullptr;
PFN_vkCmdPushConstants vkCmdPushConstants = nullptr;
PFN_vkCmdSetDepthBias vkCmdSetDepthBias = nullptr;
PFN_vkCmdSetScissor vkCmdSetScissor = nullptr;
PFN_vkCmdSetViewport vkCmdSetViewport = nullptr;
PFN_vkCreateBuffer vkCreateBuffer = nullptr;
PFN_vkCreateCommandPool vkCreateCommandPool = nullptr;
PFN_vkCreateDescriptorPool vkCreateDescriptorPool = nullptr;
PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout = nullptr;
PFN_vkCreateDevice vkCreateDevice = nullptr;
PFN_vkCreateFence vkCreateFence = nullptr;
PFN_vkCreateFramebuffer vkCreateFramebuffer = nullptr;
PFN_vkCreateGraphicsPipelines vkCreateGraphicsPipelines = nullptr;
PFN_vkCreateImage vkCreateImage = nullptr;
PFN_vkCreateImageView vkCreateImageView = nullptr;
PFN_vkCreateInstance vkCreateInstance = nullptr;
PFN_vkCreatePipelineCache vkCreatePipelineCache = nullptr;
PFN_vkCreatePipelineLayout vkCreatePipelineLayout = nullptr;
PFN_vkCreateRenderPass vkCreateRenderPass = nullptr;
PFN_vkCreateSampler vkCreateSampler = nullptr;
PFN_vkCreateSemaphore vkCreateSemaphore = nullptr;
PFN_vkCreateShaderModule vkCreateShaderModule = nullptr;
PFN_vkCreateSwapchainKHR vkCreateSwapchainKHR = nullptr;
PFN_vkDestroyBuffer vkDestroyBuffer = nullptr;
PFN_vkDestroyCommandPool vkDestroyCommandPool = nullptr;
PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool = nullptr;
PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout = nullptr;
PFN_vkDestroyDevice vkDestroyDevice = nullptr;
PFN_vkDestroyFence vkDestroyFence = nullptr;
PFN_vkDestroyFramebuffer vkDestroyFramebuffer = nullptr;
PFN_vkDestroyImage vkDestroyImage = nullptr;
PFN_vkDestroyImageView vkDestroyImageView = nullptr;
PFN_vkDestroyInstance vkDestroyInstance = nullptr;
PFN_vkDestroyPipeline vkDestroyPipeline = nullptr;
PFN_vkDestroyPipelineCache vkDestroyPipelineCache = nullptr;
PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = nullptr;
PFN_vkDestroyRenderPass vkDestroyRenderPass = nullptr;
PFN_vkDestroySampler vkDestroySampler = nullptr;
PFN_vkDestroySemaphore vkDestroySemaphore = nullptr;
PFN_vkDestroyShaderModule vkDestroyShaderModule = nullptr;
PFN_vkDestroySurfaceKHR vkDestroySurfaceKHR = nullptr;
PFN_vkDestroySwapchainKHR vkDestroySwapchainKHR = nullptr;
PFN_vkDeviceWaitIdle vkDeviceWaitIdle = nullptr;
PFN_vkEndCommandBuffer vkEndCommandBuffer = nullptr;
PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties = nullptr;
PFN_vkEnumerateInstanceExtensionProperties vkEnumerateInstanceExtensionProperties = nullptr;
PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices = nullptr;
PFN_vkFlushMappedMemoryRanges vkFlushMappedMemoryRanges = nullptr;
PFN_vkFreeCommandBuffers vkFreeCommandBuffers = nullptr;
PFN_vkFreeDescriptorSets vkFreeDescriptorSets = nullptr;
PFN_vkFreeMemory vkFreeMemory = nullptr;
PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements = nullptr;
PFN_vkGetDeviceQueue vkGetDeviceQueue = nullptr;
PFN_vkGetImageMemoryRequirements vkGetImageMemoryRequirements = nullptr;
PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
PFN_vkGetPhysicalDeviceFeatures vkGetPhysicalDeviceFeatures = nullptr;
PFN_vkGetPhysicalDeviceFormatProperties vkGetPhysicalDeviceFormatProperties = nullptr;
PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties = nullptr;
PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties = nullptr;
PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR vkGetPhysicalDeviceSurfaceCapabilitiesKHR = nullptr;
PFN_vkGetPhysicalDeviceSurfaceFormatsKHR vkGetPhysicalDeviceSurfaceFormatsKHR = nullptr;
PFN_vkGetPhysicalDeviceSurfacePresentModesKHR vkGetPhysicalDeviceSurfacePresentModesKHR = nullptr;
PFN_vkGetPhysicalDeviceSurfaceSupportKHR vkGetPhysicalDeviceSurfaceSupportKHR = nullptr;
PFN_vkGetPipelineCacheData vkGetPipelineCacheData = nullptr;
PFN_vkGetSwapchainImagesKHR vkGetSwapchainImagesKHR = nullptr;
PFN_vkMapMemory vkMapMemory = nullptr;
PFN_vkQueuePresentKHR vkQueuePresentKHR = nullptr;
PFN_vkQueueSubmit vkQueueSubmit = nullptr;
PFN_vkQueueWaitIdle vkQueueWaitIdle = nullptr;
PFN_vkResetCommandPool vkResetCommandPool = nullptr;
PFN_vkResetDescriptorPool vkResetDescriptorPool = nullptr;
PFN_vkResetFences vkResetFences = nullptr;
PFN_vkUnmapMemory vkUnmapMemory = nullptr;
PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = nullptr;
PFN_vkWaitForFences vkWaitForFences = nullptr;
void* gVulkanLib = nullptr;
bool Vulkan_LoadLibrary() {
    if (gVulkanLib != nullptr) return true;
#if defined(__ANDROID__)
    gVulkanLib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
#elif defined(__APPLE__)
    gVulkanLib = dlopen("libvulkan.1.dylib", RTLD_NOW | RTLD_LOCAL);
#else
    gVulkanLib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
    if (gVulkanLib == nullptr) {
        SPDLOG_WARN("Vulkan: dlopen libvulkan failed: {}", dlerror());
        return false;
    }
    vkAcquireNextImageKHR = reinterpret_cast<PFN_vkAcquireNextImageKHR>(dlsym(gVulkanLib, "vkAcquireNextImageKHR"));
    vkAllocateCommandBuffers = reinterpret_cast<PFN_vkAllocateCommandBuffers>(dlsym(gVulkanLib, "vkAllocateCommandBuffers"));
    vkAllocateDescriptorSets = reinterpret_cast<PFN_vkAllocateDescriptorSets>(dlsym(gVulkanLib, "vkAllocateDescriptorSets"));
    vkAllocateMemory = reinterpret_cast<PFN_vkAllocateMemory>(dlsym(gVulkanLib, "vkAllocateMemory"));
    vkBeginCommandBuffer = reinterpret_cast<PFN_vkBeginCommandBuffer>(dlsym(gVulkanLib, "vkBeginCommandBuffer"));
    vkBindBufferMemory = reinterpret_cast<PFN_vkBindBufferMemory>(dlsym(gVulkanLib, "vkBindBufferMemory"));
    vkBindImageMemory = reinterpret_cast<PFN_vkBindImageMemory>(dlsym(gVulkanLib, "vkBindImageMemory"));
    vkCmdBeginRenderPass = reinterpret_cast<PFN_vkCmdBeginRenderPass>(dlsym(gVulkanLib, "vkCmdBeginRenderPass"));
    vkCmdBindDescriptorSets = reinterpret_cast<PFN_vkCmdBindDescriptorSets>(dlsym(gVulkanLib, "vkCmdBindDescriptorSets"));
    vkCmdBindIndexBuffer = reinterpret_cast<PFN_vkCmdBindIndexBuffer>(dlsym(gVulkanLib, "vkCmdBindIndexBuffer"));
    vkCmdBindPipeline = reinterpret_cast<PFN_vkCmdBindPipeline>(dlsym(gVulkanLib, "vkCmdBindPipeline"));
    vkCmdBindVertexBuffers = reinterpret_cast<PFN_vkCmdBindVertexBuffers>(dlsym(gVulkanLib, "vkCmdBindVertexBuffers"));
    vkCmdBlitImage = reinterpret_cast<PFN_vkCmdBlitImage>(dlsym(gVulkanLib, "vkCmdBlitImage"));
    vkCmdClearAttachments = reinterpret_cast<PFN_vkCmdClearAttachments>(dlsym(gVulkanLib, "vkCmdClearAttachments"));
    vkCmdClearColorImage = reinterpret_cast<PFN_vkCmdClearColorImage>(dlsym(gVulkanLib, "vkCmdClearColorImage"));
    vkCmdCopyBufferToImage = reinterpret_cast<PFN_vkCmdCopyBufferToImage>(dlsym(gVulkanLib, "vkCmdCopyBufferToImage"));
    vkCmdCopyImage = reinterpret_cast<PFN_vkCmdCopyImage>(dlsym(gVulkanLib, "vkCmdCopyImage"));
    vkCmdCopyImageToBuffer = reinterpret_cast<PFN_vkCmdCopyImageToBuffer>(dlsym(gVulkanLib, "vkCmdCopyImageToBuffer"));
    vkCmdDraw = reinterpret_cast<PFN_vkCmdDraw>(dlsym(gVulkanLib, "vkCmdDraw"));
    vkCmdDrawIndexed = reinterpret_cast<PFN_vkCmdDrawIndexed>(dlsym(gVulkanLib, "vkCmdDrawIndexed"));
    vkCmdEndRenderPass = reinterpret_cast<PFN_vkCmdEndRenderPass>(dlsym(gVulkanLib, "vkCmdEndRenderPass"));
    vkCmdPipelineBarrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(dlsym(gVulkanLib, "vkCmdPipelineBarrier"));
    vkCmdPushConstants = reinterpret_cast<PFN_vkCmdPushConstants>(dlsym(gVulkanLib, "vkCmdPushConstants"));
    vkCmdSetDepthBias = reinterpret_cast<PFN_vkCmdSetDepthBias>(dlsym(gVulkanLib, "vkCmdSetDepthBias"));
    vkCmdSetScissor = reinterpret_cast<PFN_vkCmdSetScissor>(dlsym(gVulkanLib, "vkCmdSetScissor"));
    vkCmdSetViewport = reinterpret_cast<PFN_vkCmdSetViewport>(dlsym(gVulkanLib, "vkCmdSetViewport"));
    vkCreateBuffer = reinterpret_cast<PFN_vkCreateBuffer>(dlsym(gVulkanLib, "vkCreateBuffer"));
    vkCreateCommandPool = reinterpret_cast<PFN_vkCreateCommandPool>(dlsym(gVulkanLib, "vkCreateCommandPool"));
    vkCreateDescriptorPool = reinterpret_cast<PFN_vkCreateDescriptorPool>(dlsym(gVulkanLib, "vkCreateDescriptorPool"));
    vkCreateDescriptorSetLayout = reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(dlsym(gVulkanLib, "vkCreateDescriptorSetLayout"));
    vkCreateDevice = reinterpret_cast<PFN_vkCreateDevice>(dlsym(gVulkanLib, "vkCreateDevice"));
    vkCreateFence = reinterpret_cast<PFN_vkCreateFence>(dlsym(gVulkanLib, "vkCreateFence"));
    vkCreateFramebuffer = reinterpret_cast<PFN_vkCreateFramebuffer>(dlsym(gVulkanLib, "vkCreateFramebuffer"));
    vkCreateGraphicsPipelines = reinterpret_cast<PFN_vkCreateGraphicsPipelines>(dlsym(gVulkanLib, "vkCreateGraphicsPipelines"));
    vkCreateImage = reinterpret_cast<PFN_vkCreateImage>(dlsym(gVulkanLib, "vkCreateImage"));
    vkCreateImageView = reinterpret_cast<PFN_vkCreateImageView>(dlsym(gVulkanLib, "vkCreateImageView"));
    vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(dlsym(gVulkanLib, "vkCreateInstance"));
    vkCreatePipelineCache = reinterpret_cast<PFN_vkCreatePipelineCache>(dlsym(gVulkanLib, "vkCreatePipelineCache"));
    vkCreatePipelineLayout = reinterpret_cast<PFN_vkCreatePipelineLayout>(dlsym(gVulkanLib, "vkCreatePipelineLayout"));
    vkCreateRenderPass = reinterpret_cast<PFN_vkCreateRenderPass>(dlsym(gVulkanLib, "vkCreateRenderPass"));
    vkCreateSampler = reinterpret_cast<PFN_vkCreateSampler>(dlsym(gVulkanLib, "vkCreateSampler"));
    vkCreateSemaphore = reinterpret_cast<PFN_vkCreateSemaphore>(dlsym(gVulkanLib, "vkCreateSemaphore"));
    vkCreateShaderModule = reinterpret_cast<PFN_vkCreateShaderModule>(dlsym(gVulkanLib, "vkCreateShaderModule"));
    vkCreateSwapchainKHR = reinterpret_cast<PFN_vkCreateSwapchainKHR>(dlsym(gVulkanLib, "vkCreateSwapchainKHR"));
    vkDestroyBuffer = reinterpret_cast<PFN_vkDestroyBuffer>(dlsym(gVulkanLib, "vkDestroyBuffer"));
    vkDestroyCommandPool = reinterpret_cast<PFN_vkDestroyCommandPool>(dlsym(gVulkanLib, "vkDestroyCommandPool"));
    vkDestroyDescriptorPool = reinterpret_cast<PFN_vkDestroyDescriptorPool>(dlsym(gVulkanLib, "vkDestroyDescriptorPool"));
    vkDestroyDescriptorSetLayout = reinterpret_cast<PFN_vkDestroyDescriptorSetLayout>(dlsym(gVulkanLib, "vkDestroyDescriptorSetLayout"));
    vkDestroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(dlsym(gVulkanLib, "vkDestroyDevice"));
    vkDestroyFence = reinterpret_cast<PFN_vkDestroyFence>(dlsym(gVulkanLib, "vkDestroyFence"));
    vkDestroyFramebuffer = reinterpret_cast<PFN_vkDestroyFramebuffer>(dlsym(gVulkanLib, "vkDestroyFramebuffer"));
    vkDestroyImage = reinterpret_cast<PFN_vkDestroyImage>(dlsym(gVulkanLib, "vkDestroyImage"));
    vkDestroyImageView = reinterpret_cast<PFN_vkDestroyImageView>(dlsym(gVulkanLib, "vkDestroyImageView"));
    vkDestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(dlsym(gVulkanLib, "vkDestroyInstance"));
    vkDestroyPipeline = reinterpret_cast<PFN_vkDestroyPipeline>(dlsym(gVulkanLib, "vkDestroyPipeline"));
    vkDestroyPipelineCache = reinterpret_cast<PFN_vkDestroyPipelineCache>(dlsym(gVulkanLib, "vkDestroyPipelineCache"));
    vkDestroyPipelineLayout = reinterpret_cast<PFN_vkDestroyPipelineLayout>(dlsym(gVulkanLib, "vkDestroyPipelineLayout"));
    vkDestroyRenderPass = reinterpret_cast<PFN_vkDestroyRenderPass>(dlsym(gVulkanLib, "vkDestroyRenderPass"));
    vkDestroySampler = reinterpret_cast<PFN_vkDestroySampler>(dlsym(gVulkanLib, "vkDestroySampler"));
    vkDestroySemaphore = reinterpret_cast<PFN_vkDestroySemaphore>(dlsym(gVulkanLib, "vkDestroySemaphore"));
    vkDestroyShaderModule = reinterpret_cast<PFN_vkDestroyShaderModule>(dlsym(gVulkanLib, "vkDestroyShaderModule"));
    vkDestroySurfaceKHR = reinterpret_cast<PFN_vkDestroySurfaceKHR>(dlsym(gVulkanLib, "vkDestroySurfaceKHR"));
    vkDestroySwapchainKHR = reinterpret_cast<PFN_vkDestroySwapchainKHR>(dlsym(gVulkanLib, "vkDestroySwapchainKHR"));
    vkDeviceWaitIdle = reinterpret_cast<PFN_vkDeviceWaitIdle>(dlsym(gVulkanLib, "vkDeviceWaitIdle"));
    vkEndCommandBuffer = reinterpret_cast<PFN_vkEndCommandBuffer>(dlsym(gVulkanLib, "vkEndCommandBuffer"));
    vkEnumerateDeviceExtensionProperties = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(dlsym(gVulkanLib, "vkEnumerateDeviceExtensionProperties"));
    vkEnumerateInstanceExtensionProperties = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(dlsym(gVulkanLib, "vkEnumerateInstanceExtensionProperties"));
    vkEnumeratePhysicalDevices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(dlsym(gVulkanLib, "vkEnumeratePhysicalDevices"));
    vkFlushMappedMemoryRanges = reinterpret_cast<PFN_vkFlushMappedMemoryRanges>(dlsym(gVulkanLib, "vkFlushMappedMemoryRanges"));
    vkFreeCommandBuffers = reinterpret_cast<PFN_vkFreeCommandBuffers>(dlsym(gVulkanLib, "vkFreeCommandBuffers"));
    vkFreeDescriptorSets = reinterpret_cast<PFN_vkFreeDescriptorSets>(dlsym(gVulkanLib, "vkFreeDescriptorSets"));
    vkFreeMemory = reinterpret_cast<PFN_vkFreeMemory>(dlsym(gVulkanLib, "vkFreeMemory"));
    vkGetBufferMemoryRequirements = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(dlsym(gVulkanLib, "vkGetBufferMemoryRequirements"));
    vkGetDeviceQueue = reinterpret_cast<PFN_vkGetDeviceQueue>(dlsym(gVulkanLib, "vkGetDeviceQueue"));
    vkGetImageMemoryRequirements = reinterpret_cast<PFN_vkGetImageMemoryRequirements>(dlsym(gVulkanLib, "vkGetImageMemoryRequirements"));
    vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(gVulkanLib, "vkGetInstanceProcAddr"));
    vkGetPhysicalDeviceFeatures = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures>(dlsym(gVulkanLib, "vkGetPhysicalDeviceFeatures"));
    vkGetPhysicalDeviceFormatProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(dlsym(gVulkanLib, "vkGetPhysicalDeviceFormatProperties"));
    vkGetPhysicalDeviceMemoryProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(dlsym(gVulkanLib, "vkGetPhysicalDeviceMemoryProperties"));
    vkGetPhysicalDeviceProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(dlsym(gVulkanLib, "vkGetPhysicalDeviceProperties"));
    vkGetPhysicalDeviceQueueFamilyProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(dlsym(gVulkanLib, "vkGetPhysicalDeviceQueueFamilyProperties"));
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(dlsym(gVulkanLib, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"));
    vkGetPhysicalDeviceSurfaceFormatsKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceFormatsKHR>(dlsym(gVulkanLib, "vkGetPhysicalDeviceSurfaceFormatsKHR"));
    vkGetPhysicalDeviceSurfacePresentModesKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfacePresentModesKHR>(dlsym(gVulkanLib, "vkGetPhysicalDeviceSurfacePresentModesKHR"));
    vkGetPhysicalDeviceSurfaceSupportKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceSupportKHR>(dlsym(gVulkanLib, "vkGetPhysicalDeviceSurfaceSupportKHR"));
    vkGetPipelineCacheData = reinterpret_cast<PFN_vkGetPipelineCacheData>(dlsym(gVulkanLib, "vkGetPipelineCacheData"));
    vkGetSwapchainImagesKHR = reinterpret_cast<PFN_vkGetSwapchainImagesKHR>(dlsym(gVulkanLib, "vkGetSwapchainImagesKHR"));
    vkMapMemory = reinterpret_cast<PFN_vkMapMemory>(dlsym(gVulkanLib, "vkMapMemory"));
    vkQueuePresentKHR = reinterpret_cast<PFN_vkQueuePresentKHR>(dlsym(gVulkanLib, "vkQueuePresentKHR"));
    vkQueueSubmit = reinterpret_cast<PFN_vkQueueSubmit>(dlsym(gVulkanLib, "vkQueueSubmit"));
    vkQueueWaitIdle = reinterpret_cast<PFN_vkQueueWaitIdle>(dlsym(gVulkanLib, "vkQueueWaitIdle"));
    vkResetCommandPool = reinterpret_cast<PFN_vkResetCommandPool>(dlsym(gVulkanLib, "vkResetCommandPool"));
    vkResetDescriptorPool = reinterpret_cast<PFN_vkResetDescriptorPool>(dlsym(gVulkanLib, "vkResetDescriptorPool"));
    vkResetFences = reinterpret_cast<PFN_vkResetFences>(dlsym(gVulkanLib, "vkResetFences"));
    vkUnmapMemory = reinterpret_cast<PFN_vkUnmapMemory>(dlsym(gVulkanLib, "vkUnmapMemory"));
    vkUpdateDescriptorSets = reinterpret_cast<PFN_vkUpdateDescriptorSets>(dlsym(gVulkanLib, "vkUpdateDescriptorSets"));
    vkWaitForFences = reinterpret_cast<PFN_vkWaitForFences>(dlsym(gVulkanLib, "vkWaitForFences"));
    bool ok = true;
    if (vkAcquireNextImageKHR == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkAcquireNextImageKHR"); ok = false; }
    if (vkAllocateCommandBuffers == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkAllocateCommandBuffers"); ok = false; }
    if (vkAllocateDescriptorSets == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkAllocateDescriptorSets"); ok = false; }
    if (vkAllocateMemory == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkAllocateMemory"); ok = false; }
    if (vkBeginCommandBuffer == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkBeginCommandBuffer"); ok = false; }
    if (vkBindBufferMemory == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkBindBufferMemory"); ok = false; }
    if (vkBindImageMemory == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkBindImageMemory"); ok = false; }
    if (vkCmdBeginRenderPass == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdBeginRenderPass"); ok = false; }
    if (vkCmdBindDescriptorSets == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdBindDescriptorSets"); ok = false; }
    if (vkCmdBindIndexBuffer == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdBindIndexBuffer"); ok = false; }
    if (vkCmdBindPipeline == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdBindPipeline"); ok = false; }
    if (vkCmdBindVertexBuffers == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdBindVertexBuffers"); ok = false; }
    if (vkCmdBlitImage == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdBlitImage"); ok = false; }
    if (vkCmdClearAttachments == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdClearAttachments"); ok = false; }
    if (vkCmdClearColorImage == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdClearColorImage"); ok = false; }
    if (vkCmdCopyBufferToImage == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdCopyBufferToImage"); ok = false; }
    if (vkCmdCopyImage == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdCopyImage"); ok = false; }
    if (vkCmdCopyImageToBuffer == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdCopyImageToBuffer"); ok = false; }
    if (vkCmdDraw == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdDraw"); ok = false; }
    if (vkCmdDrawIndexed == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdDrawIndexed"); ok = false; }
    if (vkCmdEndRenderPass == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdEndRenderPass"); ok = false; }
    if (vkCmdPipelineBarrier == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdPipelineBarrier"); ok = false; }
    if (vkCmdPushConstants == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdPushConstants"); ok = false; }
    if (vkCmdSetDepthBias == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdSetDepthBias"); ok = false; }
    if (vkCmdSetScissor == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdSetScissor"); ok = false; }
    if (vkCmdSetViewport == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCmdSetViewport"); ok = false; }
    if (vkCreateBuffer == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateBuffer"); ok = false; }
    if (vkCreateCommandPool == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateCommandPool"); ok = false; }
    if (vkCreateDescriptorPool == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateDescriptorPool"); ok = false; }
    if (vkCreateDescriptorSetLayout == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateDescriptorSetLayout"); ok = false; }
    if (vkCreateDevice == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateDevice"); ok = false; }
    if (vkCreateFence == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateFence"); ok = false; }
    if (vkCreateFramebuffer == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateFramebuffer"); ok = false; }
    if (vkCreateGraphicsPipelines == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateGraphicsPipelines"); ok = false; }
    if (vkCreateImage == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateImage"); ok = false; }
    if (vkCreateImageView == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateImageView"); ok = false; }
    if (vkCreateInstance == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateInstance"); ok = false; }
    if (vkCreatePipelineCache == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreatePipelineCache"); ok = false; }
    if (vkCreatePipelineLayout == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreatePipelineLayout"); ok = false; }
    if (vkCreateRenderPass == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateRenderPass"); ok = false; }
    if (vkCreateSampler == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateSampler"); ok = false; }
    if (vkCreateSemaphore == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateSemaphore"); ok = false; }
    if (vkCreateShaderModule == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateShaderModule"); ok = false; }
    if (vkCreateSwapchainKHR == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkCreateSwapchainKHR"); ok = false; }
    if (vkDestroyBuffer == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroyBuffer"); ok = false; }
    if (vkDestroyCommandPool == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroyCommandPool"); ok = false; }
    if (vkDestroyDescriptorPool == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroyDescriptorPool"); ok = false; }
    if (vkDestroyDescriptorSetLayout == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroyDescriptorSetLayout"); ok = false; }
    if (vkDestroyDevice == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroyDevice"); ok = false; }
    if (vkDestroyFence == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroyFence"); ok = false; }
    if (vkDestroyFramebuffer == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroyFramebuffer"); ok = false; }
    if (vkDestroyImage == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroyImage"); ok = false; }
    if (vkDestroyImageView == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroyImageView"); ok = false; }
    if (vkDestroyInstance == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroyInstance"); ok = false; }
    if (vkDestroyPipeline == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroyPipeline"); ok = false; }
    if (vkDestroyPipelineCache == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroyPipelineCache"); ok = false; }
    if (vkDestroyPipelineLayout == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroyPipelineLayout"); ok = false; }
    if (vkDestroyRenderPass == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroyRenderPass"); ok = false; }
    if (vkDestroySampler == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroySampler"); ok = false; }
    if (vkDestroySemaphore == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroySemaphore"); ok = false; }
    if (vkDestroyShaderModule == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroyShaderModule"); ok = false; }
    if (vkDestroySurfaceKHR == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroySurfaceKHR"); ok = false; }
    if (vkDestroySwapchainKHR == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDestroySwapchainKHR"); ok = false; }
    if (vkDeviceWaitIdle == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkDeviceWaitIdle"); ok = false; }
    if (vkEndCommandBuffer == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkEndCommandBuffer"); ok = false; }
    if (vkEnumerateDeviceExtensionProperties == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkEnumerateDeviceExtensionProperties"); ok = false; }
    if (vkEnumerateInstanceExtensionProperties == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkEnumerateInstanceExtensionProperties"); ok = false; }
    if (vkEnumeratePhysicalDevices == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkEnumeratePhysicalDevices"); ok = false; }
    if (vkFlushMappedMemoryRanges == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkFlushMappedMemoryRanges"); ok = false; }
    if (vkFreeCommandBuffers == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkFreeCommandBuffers"); ok = false; }
    if (vkFreeDescriptorSets == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkFreeDescriptorSets"); ok = false; }
    if (vkFreeMemory == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkFreeMemory"); ok = false; }
    if (vkGetBufferMemoryRequirements == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkGetBufferMemoryRequirements"); ok = false; }
    if (vkGetDeviceQueue == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkGetDeviceQueue"); ok = false; }
    if (vkGetImageMemoryRequirements == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkGetImageMemoryRequirements"); ok = false; }
    if (vkGetInstanceProcAddr == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkGetInstanceProcAddr"); ok = false; }
    if (vkGetPhysicalDeviceFeatures == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkGetPhysicalDeviceFeatures"); ok = false; }
    if (vkGetPhysicalDeviceFormatProperties == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkGetPhysicalDeviceFormatProperties"); ok = false; }
    if (vkGetPhysicalDeviceMemoryProperties == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkGetPhysicalDeviceMemoryProperties"); ok = false; }
    if (vkGetPhysicalDeviceProperties == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkGetPhysicalDeviceProperties"); ok = false; }
    if (vkGetPhysicalDeviceQueueFamilyProperties == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkGetPhysicalDeviceQueueFamilyProperties"); ok = false; }
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkGetPhysicalDeviceSurfaceCapabilitiesKHR"); ok = false; }
    if (vkGetPhysicalDeviceSurfaceFormatsKHR == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkGetPhysicalDeviceSurfaceFormatsKHR"); ok = false; }
    if (vkGetPhysicalDeviceSurfacePresentModesKHR == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkGetPhysicalDeviceSurfacePresentModesKHR"); ok = false; }
    if (vkGetPhysicalDeviceSurfaceSupportKHR == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkGetPhysicalDeviceSurfaceSupportKHR"); ok = false; }
    if (vkGetPipelineCacheData == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkGetPipelineCacheData"); ok = false; }
    if (vkGetSwapchainImagesKHR == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkGetSwapchainImagesKHR"); ok = false; }
    if (vkMapMemory == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkMapMemory"); ok = false; }
    if (vkQueuePresentKHR == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkQueuePresentKHR"); ok = false; }
    if (vkQueueSubmit == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkQueueSubmit"); ok = false; }
    if (vkQueueWaitIdle == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkQueueWaitIdle"); ok = false; }
    if (vkResetCommandPool == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkResetCommandPool"); ok = false; }
    if (vkResetDescriptorPool == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkResetDescriptorPool"); ok = false; }
    if (vkResetFences == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkResetFences"); ok = false; }
    if (vkUnmapMemory == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkUnmapMemory"); ok = false; }
    if (vkUpdateDescriptorSets == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkUpdateDescriptorSets"); ok = false; }
    if (vkWaitForFences == nullptr) { SPDLOG_WARN("Vulkan: missing symbol vkWaitForFences"); ok = false; }
    if (!ok) { dlclose(gVulkanLib); gVulkanLib = nullptr; }
    return ok;
}
} // namespace

#define VK_CHECK(expr)                                                   \
    do {                                                                 \
        VkResult _res = (expr);                                          \
        if (_res != VK_SUCCESS) {                                        \
            SPDLOG_ERROR("Vulkan error {} at {}: " #expr, (int)_res, __LINE__); \
        }                                                                \
    } while (0)

namespace Fast {

class GfxRenderingAPIVK;
// The active Vulkan backend, if any, for SDL surface-event forwarding.
static GfxRenderingAPIVK* gActiveVkApi = nullptr;

// MARK: - Shader generation (prism -> Vulkan GLSL -> SPIR-V via shaderc)

#define VK_RAND_NOISE "((random(vec3(floor(gl_FragCoord.xy * frameU.noise_scale), float(frameU.frame_count))) + 1.0) / 2.0)"

static const char* vk_shader_item_to_str(uint32_t item, bool with_alpha, bool only_alpha, bool inputs_have_alpha,
                                         bool first_cycle, bool hint_single_element) {
    // Same operand mapping as the OpenGL backend: combiner inputs arrive as
    // per-vertex varyings vInput1..vInput4 (CPU-resolved by the interpreter).
    if (!only_alpha) {
        switch (item) {
            case SHADER_0:
                return with_alpha ? "vec4(0.0, 0.0, 0.0, 0.0)" : "vec3(0.0, 0.0, 0.0)";
            case SHADER_1:
                return with_alpha ? "vec4(1.0, 1.0, 1.0, 1.0)" : "vec3(1.0, 1.0, 1.0)";
            case SHADER_INPUT_1:
                return with_alpha || !inputs_have_alpha ? "vInput1" : "vInput1.rgb";
            case SHADER_INPUT_2:
                return with_alpha || !inputs_have_alpha ? "vInput2" : "vInput2.rgb";
            case SHADER_INPUT_3:
                return with_alpha || !inputs_have_alpha ? "vInput3" : "vInput3.rgb";
            case SHADER_INPUT_4:
                return with_alpha || !inputs_have_alpha ? "vInput4" : "vInput4.rgb";
            case SHADER_TEXEL0:
                return first_cycle ? (with_alpha ? "texVal0" : "texVal0.rgb")
                                   : (with_alpha ? "texVal1" : "texVal1.rgb");
            case SHADER_TEXEL0A:
                return first_cycle
                           ? (hint_single_element ? "texVal0.a"
                                                  : (with_alpha ? "vec4(texVal0.a, texVal0.a, texVal0.a, texVal0.a)"
                                                                : "vec3(texVal0.a, texVal0.a, texVal0.a)"))
                           : (hint_single_element ? "texVal1.a"
                                                  : (with_alpha ? "vec4(texVal1.a, texVal1.a, texVal1.a, texVal1.a)"
                                                                : "vec3(texVal1.a, texVal1.a, texVal1.a)"));
            case SHADER_TEXEL1A:
                return first_cycle
                           ? (hint_single_element ? "texVal1.a"
                                                  : (with_alpha ? "vec4(texVal1.a, texVal1.a, texVal1.a, texVal1.a)"
                                                                : "vec3(texVal1.a, texVal1.a, texVal1.a)"))
                           : (hint_single_element ? "texVal0.a"
                                                  : (with_alpha ? "vec4(texVal0.a, texVal0.a, texVal0.a, texVal0.a)"
                                                                : "vec3(texVal0.a, texVal0.a, texVal0.a)"));
            case SHADER_TEXEL1:
                return first_cycle ? (with_alpha ? "texVal1" : "texVal1.rgb")
                                   : (with_alpha ? "texVal0" : "texVal0.rgb");
            case SHADER_COMBINED:
                return with_alpha ? "texel" : "texel.rgb";
            case SHADER_NOISE:
                return with_alpha ? "vec4(" VK_RAND_NOISE ", " VK_RAND_NOISE ", " VK_RAND_NOISE ", " VK_RAND_NOISE ")"
                                  : "vec3(" VK_RAND_NOISE ", " VK_RAND_NOISE ", " VK_RAND_NOISE ")";
        }
    } else {
        switch (item) {
            case SHADER_0:
                return "0.0";
            case SHADER_1:
                return "1.0";
            case SHADER_INPUT_1:
                return "vInput1.a";
            case SHADER_INPUT_2:
                return "vInput2.a";
            case SHADER_INPUT_3:
                return "vInput3.a";
            case SHADER_INPUT_4:
                return "vInput4.a";
            case SHADER_TEXEL0:
            case SHADER_TEXEL0A:
                return first_cycle ? "texVal0.a" : "texVal1.a";
            case SHADER_TEXEL1A:
            case SHADER_TEXEL1:
                return first_cycle ? "texVal1.a" : "texVal0.a";
            case SHADER_COMBINED:
                return "texel.a";
            case SHADER_NOISE:
                return VK_RAND_NOISE;
        }
    }
    return "";
}

static bool vk_get_bool(prism::ContextTypes* value) {
    if (std::holds_alternative<int>(*value)) {
        return std::get<int>(*value) == 1;
    }
    return false;
}

static prism::ContextTypes* vk_append_formula(prism::ContextTypes* _, prism::ContextTypes* a_arg,
                                              prism::ContextTypes* a_single, prism::ContextTypes* a_mult,
                                              prism::ContextTypes* a_mix, prism::ContextTypes* a_with_alpha,
                                              prism::ContextTypes* a_only_alpha, prism::ContextTypes* a_alpha,
                                              prism::ContextTypes* a_first_cycle) {
    auto c = std::get<prism::MTDArray<int>>(*a_arg);
    bool do_single = vk_get_bool(a_single);
    bool do_multiply = vk_get_bool(a_mult);
    bool do_mix = vk_get_bool(a_mix);
    bool with_alpha = vk_get_bool(a_with_alpha);
    bool only_alpha = vk_get_bool(a_only_alpha);
    bool opt_alpha = vk_get_bool(a_alpha);
    bool first_cycle = vk_get_bool(a_first_cycle);
    std::string out;
    if (do_single) {
        out += vk_shader_item_to_str(c.at(only_alpha, 3), with_alpha, only_alpha, opt_alpha, first_cycle, false);
    } else if (do_multiply) {
        out += vk_shader_item_to_str(c.at(only_alpha, 0), with_alpha, only_alpha, opt_alpha, first_cycle, false);
        out += " * ";
        out += vk_shader_item_to_str(c.at(only_alpha, 2), with_alpha, only_alpha, opt_alpha, first_cycle, true);
    } else if (do_mix) {
        out += "mix(";
        out += vk_shader_item_to_str(c.at(only_alpha, 1), with_alpha, only_alpha, opt_alpha, first_cycle, false);
        out += ", ";
        out += vk_shader_item_to_str(c.at(only_alpha, 0), with_alpha, only_alpha, opt_alpha, first_cycle, false);
        out += ", ";
        out += vk_shader_item_to_str(c.at(only_alpha, 2), with_alpha, only_alpha, opt_alpha, first_cycle, true);
        out += ")";
    } else {
        out += "(";
        out += vk_shader_item_to_str(c.at(only_alpha, 0), with_alpha, only_alpha, opt_alpha, first_cycle, false);
        out += " - ";
        out += vk_shader_item_to_str(c.at(only_alpha, 1), with_alpha, only_alpha, opt_alpha, first_cycle, false);
        out += ") * ";
        out += vk_shader_item_to_str(c.at(only_alpha, 2), with_alpha, only_alpha, opt_alpha, first_cycle, true);
        out += " + ";
        out += vk_shader_item_to_str(c.at(only_alpha, 3), with_alpha, only_alpha, opt_alpha, first_cycle, false);
    }
    return new prism::ContextTypes{ out };
}

static std::optional<std::string> vulkan_include_fs(const std::string& path) {
    auto init = std::make_shared<Ship::ResourceInitData>();
    init->Type = (uint32_t)Ship::ResourceType::Shader;
    init->ByteOrder = Ship::Endianness::Native;
    init->Format = RESOURCE_FORMAT_BINARY;
    auto res = std::static_pointer_cast<Ship::Shader>(
        Ship::Context::GetRawInstance()->GetResourceManager()->LoadResource(path, true, init));
    if (res == nullptr) {
        return std::nullopt;
    }
    return *static_cast<std::string*>(res->GetRawPointer());
}

static std::string BuildVulkanShader(const CCFeatures& cc_features, bool vertex, bool threePoint, bool srgb) {
    prism::Processor processor;
    prism::ContextItems context = {
        { "VERTEX_SHADER", vertex ? 1 : 0 },
        { "o_c", M_ARRAY(cc_features.c, int, 2, 2, 4) },
        { "o_alpha", cc_features.opt_alpha },
        { "o_fog", cc_features.opt_fog },
        { "o_texture_edge", cc_features.opt_texture_edge },
        { "o_noise", cc_features.opt_noise },
        { "o_2cyc", cc_features.opt_2cyc },
        { "o_alpha_threshold", cc_features.opt_alpha_threshold },
        { "o_invisible", cc_features.opt_invisible },
        { "o_grayscale", cc_features.opt_grayscale },
        { "o_prim_depth", cc_features.opt_prim_depth },
        { "o_textures", M_ARRAY(cc_features.usedTextures, bool, 2) },
        { "o_masks", M_ARRAY(cc_features.used_masks, bool, 2) },
        { "o_blend", M_ARRAY(cc_features.used_blend, bool, 2) },
        { "o_clamp", M_ARRAY(cc_features.clamp, bool, 2, 2) },
        { "o_inputs", cc_features.numInputs },
        { "o_do_mix", M_ARRAY(cc_features.do_mix, bool, 2, 2) },
        { "o_do_single", M_ARRAY(cc_features.do_single, bool, 2, 2) },
        { "o_do_multiply", M_ARRAY(cc_features.do_multiply, bool, 2, 2) },
        { "o_color_alpha_same", M_ARRAY(cc_features.color_alpha_same, bool, 2) },
        { "o_three_point_filtering", threePoint },
        { "srgb_mode", srgb },
        { "FILTER_THREE_POINT", FILTER_THREE_POINT },
        { "FILTER_LINEAR", FILTER_LINEAR },
        { "FILTER_NONE", FILTER_NONE },
        { "SHADER_0", SHADER_0 },
        { "SHADER_INPUT_1", SHADER_INPUT_1 },
        { "SHADER_INPUT_2", SHADER_INPUT_2 },
        { "SHADER_INPUT_3", SHADER_INPUT_3 },
        { "SHADER_INPUT_4", SHADER_INPUT_4 },
        { "SHADER_INPUT_5", SHADER_INPUT_5 },
        { "SHADER_INPUT_6", SHADER_INPUT_6 },
        { "SHADER_INPUT_7", SHADER_INPUT_7 },
        { "SHADER_TEXEL0", SHADER_TEXEL0 },
        { "SHADER_TEXEL0A", SHADER_TEXEL0A },
        { "SHADER_TEXEL1", SHADER_TEXEL1 },
        { "SHADER_TEXEL1A", SHADER_TEXEL1A },
        { "SHADER_1", SHADER_1 },
        { "SHADER_COMBINED", SHADER_COMBINED },
        { "SHADER_NOISE", SHADER_NOISE },
        { "append_formula", (InvokeFunc)vk_append_formula },
    };
    processor.populate(context);

    auto init = std::make_shared<Ship::ResourceInitData>();
    init->Type = (uint32_t)Ship::ResourceType::Shader;
    init->ByteOrder = Ship::Endianness::Native;
    init->Format = RESOURCE_FORMAT_BINARY;
    const char* shaderName = Fast::gfx_get_shader(cc_features.shader_id);
    std::string path = "shaders/vulkan/default.shader.glsl";
    if (shaderName != nullptr) {
        path = std::string(shaderName) + ".glsl";
    }

    auto res = std::static_pointer_cast<Ship::Shader>(
        Ship::Context::GetRawInstance()->GetResourceManager()->LoadResource(path, true, init));
    if (res == nullptr) {
        SPDLOG_ERROR("Failed to load the Vulkan shader template, missing shaders/vulkan in the o2r?");
        abort();
    }

    processor.load(*static_cast<std::string*>(res->GetRawPointer()));
    processor.bind_include_loader(vulkan_include_fs);
    return processor.process();
}


// SPIR-V disk cache: <app>/cache/vulkan/spirv/<hash>.spv, hash over the
// generated GLSL + stage, so a template change invalidates entries by
// construction. The directory also carries the GPU identity (see
// GfxRenderingAPIVK::CacheDir) so caches are never shared across GPUs or
// driver versions. Adapted from the PS5 cache (MIT).
static std::string& VkCacheDirStorage() {
    static std::string dir;
    return dir;
}

static bool VkReadFile(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    out.resize(n > 0 ? (size_t)n : 0);
    bool ok = n > 0 && fread(out.data(), 1, out.size(), f) == out.size();
    fclose(f);
    return ok;
}

static void VkWriteFile(const std::string& path, const void* data, size_t size) {
    std::string tmp = path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (f == nullptr) return;
    bool ok = fwrite(data, 1, size, f) == size;
    ok = (fclose(f) == 0) && ok;
    if (ok) rename(tmp.c_str(), path.c_str()); else remove(tmp.c_str());
}

static std::vector<uint32_t> CompileGlslToSpirv(const std::string& source, bool vertex) {
    static std::mutex compileMutex;
    std::lock_guard<std::mutex> lock(compileMutex);
    std::string spvPath;
    if (!VkCacheDirStorage().empty()) {
        uint64_t h = 1469598103934665603ull ^ (vertex ? 0x76 : 0x66);
        for (unsigned char c : source) { h ^= c; h *= 1099511628211ull; }
        char name[32];
        snprintf(name, sizeof(name), "%016llx.spv", (unsigned long long)h);
        spvPath = VkCacheDirStorage() + "/spirv/" + name;
        std::vector<uint8_t> bytes;
        if (VkReadFile(spvPath, bytes) && bytes.size() % 4 == 0 && bytes.size() >= 20 &&
            *(const uint32_t*)bytes.data() == 0x07230203u) {
            std::vector<uint32_t> words(bytes.size() / 4);
            memcpy(words.data(), bytes.data(), bytes.size());
            return words;
        }
    }
    static shaderc::Compiler compiler;
    shaderc::CompileOptions options;
    options.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_1);
    options.SetOptimizationLevel(shaderc_optimization_level_performance);

    auto result = compiler.CompileGlslToSpv(source, vertex ? shaderc_vertex_shader : shaderc_fragment_shader,
                                            vertex ? "fast3d.vert" : "fast3d.frag", options);
    if (result.GetCompilationStatus() != shaderc_compilation_status_success) {
        SPDLOG_ERROR("Vulkan shader compilation failed: {}", result.GetErrorMessage());
        int line = 1;
        std::stringstream ss(source);
        std::string l;
        while (std::getline(ss, l)) {
            fprintf(stderr, "%4d| %s\n", line++, l.c_str());
        }
        abort();
    }
    std::vector<uint32_t> words(result.cbegin(), result.cend());
    if (!spvPath.empty()) {
        VkWriteFile(spvPath, words.data(), words.size() * 4);
    }
    return words;
}

// MARK: - Helpers

static VkSamplerAddressMode gfx_cm_to_vk(uint32_t val, bool hasMirrorClamp) {
    switch (val) {
        case G_TX_NOMIRROR | G_TX_CLAMP:
            return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case G_TX_MIRROR | G_TX_WRAP:
            return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case G_TX_MIRROR | G_TX_CLAMP:
            return hasMirrorClamp ? VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE
                                  : VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case G_TX_NOMIRROR | G_TX_WRAP:
            return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
    return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
}

uint32_t GfxRenderingAPIVK::FindMemoryType(uint32_t typeBits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties memProps;
    vkGetPhysicalDeviceMemoryProperties(mPhysicalDevice, &memProps);
    for (uint32_t i = 0; i < memProps.memoryTypeCount; i++) {
        if ((typeBits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    SPDLOG_ERROR("Vulkan: no suitable memory type (bits {:x}, props {:x})", typeBits, (uint32_t)props);
    return UINT32_MAX;
}

bool GfxRenderingAPIVK::CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                                     VkBuffer& buffer, VkDeviceMemory& memory, uint8_t** mapped) {
    buffer = VK_NULL_HANDLE;
    memory = VK_NULL_HANDLE;
    if (mapped != nullptr) {
        *mapped = nullptr;
    }
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(mDevice, &bi, nullptr, &buffer) != VK_SUCCESS) {
        SPDLOG_ERROR("Vulkan: vkCreateBuffer failed ({} bytes)", (uint64_t)size);
        buffer = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(mDevice, buffer, &req);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = FindMemoryType(req.memoryTypeBits, props);
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(mDevice, &ai, nullptr, &memory) != VK_SUCCESS ||
        vkBindBufferMemory(mDevice, buffer, memory, 0) != VK_SUCCESS ||
        (mapped != nullptr && vkMapMemory(mDevice, memory, 0, VK_WHOLE_SIZE, 0, (void**)mapped) != VK_SUCCESS)) {
        SPDLOG_ERROR("Vulkan: buffer memory allocation failed ({} bytes)", (uint64_t)req.size);
        vkDestroyBuffer(mDevice, buffer, nullptr);
        if (memory != VK_NULL_HANDLE) {
            vkFreeMemory(mDevice, memory, nullptr);
        }
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        if (mapped != nullptr) {
            *mapped = nullptr;
        }
        return false;
    }
    return true;
}

bool GfxRenderingAPIVK::CreateImage(uint32_t width, uint32_t height, uint32_t mips, VkSampleCountFlagBits samples,
                                    VkFormat format, VkImageUsageFlags usage, VkImage& image, VkDeviceMemory& memory) {
    image = VK_NULL_HANDLE;
    memory = VK_NULL_HANDLE;
    VkImageCreateInfo ii = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.extent = { width, height, 1 };
    ii.mipLevels = mips;
    ii.arrayLayers = 1;
    ii.format = format;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ii.usage = usage;
    ii.samples = samples;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateImage(mDevice, &ii, nullptr, &image) != VK_SUCCESS) {
        SPDLOG_ERROR("Vulkan: vkCreateImage failed ({}x{}, format {})", width, height, (int)format);
        image = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(mDevice, image, &req);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(mDevice, &ai, nullptr, &memory) != VK_SUCCESS ||
        vkBindImageMemory(mDevice, image, memory, 0) != VK_SUCCESS) {
        // Scene loads allocate hundreds of textures; continuing with a null
        // image here used to segfault inside the driver with no log line.
        SPDLOG_ERROR("Vulkan: image memory allocation failed ({}x{}, {} bytes)", width, height, (uint64_t)req.size);
        vkDestroyImage(mDevice, image, nullptr);
        if (memory != VK_NULL_HANDLE) {
            vkFreeMemory(mDevice, memory, nullptr);
        }
        image = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

VkImageView GfxRenderingAPIVK::CreateImageView(VkImage image, VkFormat format, VkImageAspectFlags aspect,
                                               uint32_t mips) {
    VkImageViewCreateInfo vi = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    vi.image = image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = { aspect, 0, mips, 0, 1 };
    VkImageView view = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImageView(mDevice, &vi, nullptr, &view));
    return view;
}

void GfxRenderingAPIVK::TransitionToGeneral(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
                                            uint32_t mips) {
    VkImageMemoryBarrier barrier = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = { aspect, 0, mips, 0, 1 };
    barrier.srcAccessMask = 0;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &barrier);
}

// Conservative everything-to-everything barrier used around blits/copies.
void GfxRenderingAPIVK::FullBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier barrier = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier,
                         0, nullptr, 0, nullptr);
}

VkCommandBuffer GfxRenderingAPIVK::BeginOneShot() {
    VkCommandBufferAllocateInfo ai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    ai.commandPool = mFrames[mFrameSlot].commandPool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VK_CHECK(vkAllocateCommandBuffers(mDevice, &ai, &cmd));
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    return cmd;
}

void GfxRenderingAPIVK::EndOneShot(VkCommandBuffer cmd) {
    VK_CHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VK_CHECK(vkQueueSubmit(mQueue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(mQueue));
    vkFreeCommandBuffers(mDevice, mFrames[mFrameSlot].commandPool, 1, &cmd);
}

// Canonical render pass per (msaa, hasDepth). All attachments LOAD/STORE in
// LAYOUT_GENERAL; MSAA passes add a resolve attachment (the sampled texture).
VkRenderPass GfxRenderingAPIVK::GetRenderPass(uint32_t msaaLevel, bool hasDepth) {
    uint32_t key = msaaLevel | (hasDepth ? 1u << 8 : 0);
    auto it = mRenderPassCache.find(key);
    if (it != mRenderPassCache.end()) {
        return it->second;
    }

    bool msaa = msaaLevel > 1;
    std::vector<VkAttachmentDescription> attachments;

    VkAttachmentDescription color = {};
    color.format = mSwapchainFormat;
    color.samples = (VkSampleCountFlagBits)msaaLevel;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
    color.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
    attachments.push_back(color);

    VkAttachmentReference colorRef = { 0, VK_IMAGE_LAYOUT_GENERAL };
    VkAttachmentReference resolveRef = { VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_GENERAL };
    VkAttachmentReference depthRef = { VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_GENERAL };

    if (msaa) {
        VkAttachmentDescription resolve = color;
        resolve.samples = VK_SAMPLE_COUNT_1_BIT;
        resolve.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments.push_back(resolve);
        resolveRef.attachment = 1;
    }

    if (hasDepth) {
        VkAttachmentDescription depth = {};
        depth.format = mDepthFormat;
        depth.samples = (VkSampleCountFlagBits)msaaLevel;
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        depth.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depth.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
        depth.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
        depthRef.attachment = (uint32_t)attachments.size();
        attachments.push_back(depth);
    }

    VkSubpassDescription subpass = {};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &colorRef;
    subpass.pResolveAttachments = msaa ? &resolveRef : nullptr;
    subpass.pDepthStencilAttachment = hasDepth ? &depthRef : nullptr;

    // Conservative full external dependencies: framebuffer textures get
    // sampled by later framebuffers' draws within the same submission.
    VkSubpassDependency deps[2] = {};
    deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps[0].dstSubpass = 0;
    deps[0].srcStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    deps[0].dstStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    deps[0].srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    deps[0].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    deps[1].srcSubpass = 0;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    deps[1].srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    deps[1].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;

    VkRenderPassCreateInfo rp = { VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    rp.attachmentCount = (uint32_t)attachments.size();
    rp.pAttachments = attachments.data();
    rp.subpassCount = 1;
    rp.pSubpasses = &subpass;
    rp.dependencyCount = 2;
    rp.pDependencies = deps;

    VkRenderPass pass = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(mDevice, &rp, nullptr, &pass));
    mRenderPassCache[key] = pass;
    return pass;
}

VkSampler GfxRenderingAPIVK::GetSampler(bool linear, uint32_t cms, uint32_t cmt) {
    uint32_t key = (linear ? 1u : 0) | ((uint32_t)mCurrentFilterMode << 1) | (cms << 4) | (cmt << 12);
    auto it = mSamplerCache.find(key);
    if (it != mSamplerCache.end()) {
        return it->second;
    }

    VkSamplerCreateInfo si = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    VkFilter filter = linear && mCurrentFilterMode == FILTER_LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    si.magFilter = filter;
    si.minFilter = filter;
    // No mip chains in this backend (single-level uploads like OpenGL).
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = gfx_cm_to_vk(cms, mHasMirrorClampToEdge);
    si.addressModeV = gfx_cm_to_vk(cmt, mHasMirrorClampToEdge);
    si.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    si.minLod = 0.0f;
    si.maxLod = 0.0f;

    VkSampler sampler = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(mDevice, &si, nullptr, &sampler));
    mSamplerCache[key] = sampler;
    return sampler;
}

void GfxRenderingAPIVK::EnsureUploadCmd() {
    if (mUploadCmd != VK_NULL_HANDLE) {
        return;
    }
    VkCommandBufferAllocateInfo ai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    ai.commandPool = mFrames[mFrameSlot].commandPool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(mDevice, &ai, &mUploadCmd));
    mFrames[mFrameSlot].commandBuffers.push_back(mUploadCmd);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(mUploadCmd, &bi));
}

// Submit whatever uploads have been recorded so far and wait. Used when a
// mid-frame readback needs textures uploaded earlier in the same frame.
void GfxRenderingAPIVK::FlushUploads() {
    if (mUploadCmd == VK_NULL_HANDLE) {
        return;
    }
    VK_CHECK(vkEndCommandBuffer(mUploadCmd));
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1;
    si.pCommandBuffers = &mUploadCmd;
    VK_CHECK(vkQueueSubmit(mQueue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(mQueue));
    mUploadCmd = VK_NULL_HANDLE;
    mStagingOffset = 0;
}

// MARK: - Swapchain

void GfxRenderingAPIVK::DestroySwapchainViews() {
    for (VkFramebuffer fb : mSwapchainFramebuffers) {
        vkDestroyFramebuffer(mDevice, fb, nullptr);
    }
    mSwapchainFramebuffers.clear();
    for (VkImageView view : mSwapchainViews) {
        vkDestroyImageView(mDevice, view, nullptr);
    }
    mSwapchainViews.clear();
    // fb 0 aliases a swapchain view/framebuffer: never leave it pointing at
    // a destroyed handle (a failed recreate would otherwise draw through a
    // dangling VkFramebuffer). NewFrame re-aliases it after acquire.
    if (!mFramebuffers.empty()) {
        mFramebuffers[0].mFramebuffer = VK_NULL_HANDLE;
        TextureDataVK& tex = mTextures[mFramebuffers[0].mTextureId];
        tex.view = VK_NULL_HANDLE;
        tex.image = VK_NULL_HANDLE;
    }
}

bool GfxRenderingAPIVK::CreateSwapchain(uint32_t width, uint32_t height) {
    if (!mDeviceReady || !mSurfaceValid || mSurface == VK_NULL_HANDLE || width == 0 || height == 0) {
        mSwapchainNeedsRecreate = true;
        return false;
    }
    vkDeviceWaitIdle(mDevice);
    DestroySwapchainViews();

    VkSurfaceCapabilitiesKHR caps;
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(mPhysicalDevice, mSurface, &caps) != VK_SUCCESS) {
        SPDLOG_ERROR("Vulkan: surface capabilities query failed; will retry when the surface returns");
        mSwapchainNeedsRecreate = true;
        return false;
    }

    uint32_t formatCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(mPhysicalDevice, mSurface, &formatCount, nullptr);
    if (formatCount == 0) {
        SPDLOG_ERROR("Vulkan: surface reports no formats; will retry when the surface returns");
        mSwapchainNeedsRecreate = true;
        return false;
    }
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(mPhysicalDevice, mSurface, &formatCount, formats.data());
    formats.resize(formatCount);

    VkSurfaceFormatKHR chosen = formats[0];
    for (const auto& f : formats) {
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosen = f;
            break;
        }
    }
    mSwapchainFormat = chosen.format;

    // Orientation (the portrait/glitch bug): this app renders unrotated
    // landscape content. caps.currentTransform on a portrait-natural phone
    // in landscape is ROTATE_90/270, and declaring it as preTransform tells
    // the presentation engine the images are ALREADY pre-rotated -- so the
    // compositor presented our landscape frame as a portrait one. Declare
    // IDENTITY instead (when supported) and let the compositor rotate;
    // the compositor rotates our landscape image to the panel.
    // Only fall back to currentTransform/currentExtent when IDENTITY is
    // not supported, matching the surface's own extent in that case.
    const bool identitySupported =
        (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) != 0;
    const VkSurfaceTransformFlagBitsKHR preTransform =
        identitySupported ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR : caps.currentTransform;
    // Extent: currentExtent is authoritative when defined (it is the
    // surface size in the app's logical orientation); only when it is
    // UINT32_MAX does the app choose, from the drawable size clamped to
    // the surface limits.
    VkExtent2D extent;
    if (caps.currentExtent.width == UINT32_MAX) {
        extent = { std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width),
                   std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height) };
    } else {
        extent = caps.currentExtent;
    }
    mSwapchainExtent = extent;
    mSwapchainDrawableExtent = { width, height };
    mSwapchainPreTransform = preTransform;
    if (!identitySupported) {
        SPDLOG_WARN("Vulkan: IDENTITY preTransform unsupported; falling back to currentTransform without "
                    "pre-rotation (image may present rotated)");
    }
    if (extent.width != width || extent.height != height) {
        SPDLOG_WARN("Vulkan: swapchain extent {}x{} differs from drawable {}x{}", extent.width, extent.height,
                    width, height);
    }
    SPDLOG_INFO("Vulkan: swapchain drawable {}x{} currentExtent {}x{} extent {}x{} currentTransform {} "
                "supportedTransforms {} preTransform {}",
                width, height, caps.currentExtent.width, caps.currentExtent.height, extent.width, extent.height,
                (uint32_t)caps.currentTransform, (uint32_t)caps.supportedTransforms, (uint32_t)preTransform);

    uint32_t imageCount = std::max(caps.minImageCount + 1, 3u);
    if (caps.maxImageCount > 0) {
        imageCount = std::min(imageCount, caps.maxImageCount);
    }

    VkSwapchainCreateInfoKHR sci = { VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR };
    sci.surface = mSurface;
    sci.minImageCount = imageCount;
    sci.imageFormat = chosen.format;
    sci.imageColorSpace = chosen.colorSpace;
    sci.imageExtent = extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) &
                     caps.supportedUsageFlags;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = preTransform;
    sci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
                               ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                               : ((caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR)
                                      ? VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR
                                      : VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR);
    sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sci.clipped = VK_TRUE;
    sci.oldSwapchain = mSwapchain;

    VkSwapchainKHR newSwapchain = VK_NULL_HANDLE;
    VkResult swapResult = vkCreateSwapchainKHR(mDevice, &sci, nullptr, &newSwapchain);
    if (swapResult != VK_SUCCESS) {
        SPDLOG_ERROR("Vulkan: vkCreateSwapchainKHR failed ({}); will retry when the surface returns", (int)swapResult);
        mSwapchainNeedsRecreate = true;
        return false;
    }
    if (mSwapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(mDevice, mSwapchain, nullptr);
    }
    mSwapchain = newSwapchain;

    uint32_t count = 0;
    vkGetSwapchainImagesKHR(mDevice, mSwapchain, &count, nullptr);
    if (count == 0) {
        SPDLOG_ERROR("Vulkan: swapchain reports no images; will retry when the surface returns");
        mSwapchainNeedsRecreate = true;
        return false;
    }
    mSwapchainImages.resize(count);
    vkGetSwapchainImagesKHR(mDevice, mSwapchain, &count, mSwapchainImages.data());

    mSwapchainViews.resize(count);
    for (uint32_t i = 0; i < count; i++) {
        mSwapchainViews[i] = CreateImageView(mSwapchainImages[i], mSwapchainFormat, VK_IMAGE_ASPECT_COLOR_BIT, 1);
    }
    mSwapchainImageUsed.assign(count, false);
    // Present-wait semaphores are per swapchain image, not per frame slot:
    // a slot semaphore reused while its present is still pending is UB.
    for (VkSemaphore sem : mRenderFinishedSemaphores) {
        vkDestroySemaphore(mDevice, sem, nullptr);
    }
    mRenderFinishedSemaphores.assign(count, VK_NULL_HANDLE);
    {
        VkSemaphoreCreateInfo semInfo = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        for (uint32_t i = 0; i < count; i++) {
            VK_CHECK(vkCreateSemaphore(mDevice, &semInfo, nullptr, &mRenderFinishedSemaphores[i]));
        }
    }

    mSwapchainNeedsRecreate = false;
    RebuildScreenFramebuffer();
    return true;
}

// (Re)creates the screen depth buffer and the per-swapchain-image framebuffers.
void GfxRenderingAPIVK::RebuildScreenFramebuffer() {
    if (mFramebuffers.empty()) {
        return; // Init() hasn't created fb 0 yet; called again afterwards
    }

    FramebufferVK& fb = mFramebuffers[0];
    TextureDataVK& tex = mTextures[fb.mTextureId];

    uint32_t width = mSwapchainExtent.width;
    uint32_t height = mSwapchainExtent.height;

    if (fb.mDepthImage == VK_NULL_HANDLE || fb.mWidth != width || fb.mHeight != height) {
        if (fb.mDepthView != VK_NULL_HANDLE) {
            vkDestroyImageView(mDevice, fb.mDepthView, nullptr);
            vkDestroyImage(mDevice, fb.mDepthImage, nullptr);
            vkFreeMemory(mDevice, fb.mDepthMemory, nullptr);
        }
        CreateImage(width, height, 1, VK_SAMPLE_COUNT_1_BIT, mDepthFormat,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, fb.mDepthImage,
                    fb.mDepthMemory);
        fb.mDepthView = CreateImageView(fb.mDepthImage, mDepthFormat, VK_IMAGE_ASPECT_DEPTH_BIT, 1);

        VkCommandBuffer cmd = BeginOneShot();
        TransitionToGeneral(cmd, fb.mDepthImage, VK_IMAGE_ASPECT_DEPTH_BIT, 1);
        EndOneShot(cmd);
    }

    if (tex.imguiSet != VK_NULL_HANDLE) {
        ImGui_ImplVulkan_RemoveTexture(tex.imguiSet);
        tex.imguiSet = VK_NULL_HANDLE;
    }
    fb.mWidth = width;
    fb.mHeight = height;
    fb.mMsaaLevel = 1;
    fb.mHasDepthBuffer = true;
    fb.mRenderTarget = true;
    fb.mRenderPass = GetRenderPass(1, true);
    tex.width = width;
    tex.height = height;
    tex.isSwapchainAlias = true;

    for (VkFramebuffer f : mSwapchainFramebuffers) {
        vkDestroyFramebuffer(mDevice, f, nullptr);
    }
    mSwapchainFramebuffers.clear();
    fb.mFramebuffer = VK_NULL_HANDLE; // re-aliased by NewFrame after acquire
    tex.view = VK_NULL_HANDLE;
    tex.image = VK_NULL_HANDLE;
    mSwapchainFramebuffers.resize(mSwapchainViews.size());
    for (size_t i = 0; i < mSwapchainViews.size(); i++) {
        VkImageView attachments[2] = { mSwapchainViews[i], fb.mDepthView };
        VkFramebufferCreateInfo fci = { VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        fci.renderPass = fb.mRenderPass;
        fci.attachmentCount = 2;
        fci.pAttachments = attachments;
        fci.width = width;
        fci.height = height;
        fci.layers = 1;
        VK_CHECK(vkCreateFramebuffer(mDevice, &fci, nullptr, &mSwapchainFramebuffers[i]));
    }
}

// MARK: - ImGui & SDL hooks (called from Fast3dGui)

bool GfxRenderingAPIVK::VulkanInit(SDL_Window* window) {
    mWindow = window;
    if (!Vulkan_LoadLibrary()) {
        SPDLOG_ERROR("Vulkan: dynamic loader unavailable; cannot initialize");
        return false;
    }

    // Instance
    uint32_t sdlExtCount = 0;
    SDL_Vulkan_GetInstanceExtensions(window, &sdlExtCount, nullptr);
    std::vector<const char*> instanceExts(sdlExtCount);
    SDL_Vulkan_GetInstanceExtensions(window, &sdlExtCount, instanceExts.data());

    uint32_t availExtCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &availExtCount, nullptr);
    std::vector<VkExtensionProperties> availExts(availExtCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &availExtCount, availExts.data());
    bool hasPortabilityEnum = false;
    for (const auto& e : availExts) {
        if (strcmp(e.extensionName, "VK_KHR_portability_enumeration") == 0) {
            hasPortabilityEnum = true;
        }
    }
    if (hasPortabilityEnum) {
        instanceExts.push_back("VK_KHR_portability_enumeration");
    }

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "libultraship";
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = (uint32_t)instanceExts.size();
    ici.ppEnabledExtensionNames = instanceExts.data();
    if (hasPortabilityEnum) {
        ici.flags |= 0x00000001; // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
    }
    if (vkCreateInstance(&ici, nullptr, &mInstance) != VK_SUCCESS) {
        SPDLOG_ERROR("Vulkan: vkCreateInstance failed");
        return false;
    }

    if (!SDL_Vulkan_CreateSurface(window, mInstance, &mSurface)) {
        SPDLOG_ERROR("Vulkan: SDL_Vulkan_CreateSurface failed: {}", SDL_GetError());
        return false;
    }
    mSurfaceValid = true;

    // Physical device + queue family with graphics & present
    uint32_t devCount = 0;
    vkEnumeratePhysicalDevices(mInstance, &devCount, nullptr);
    if (devCount == 0) {
        SPDLOG_ERROR("Vulkan: no physical devices");
        return false;
    }
    std::vector<VkPhysicalDevice> devices(devCount);
    vkEnumeratePhysicalDevices(mInstance, &devCount, devices.data());

    for (VkPhysicalDevice dev : devices) {
        uint32_t qCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &qCount, nullptr);
        std::vector<VkQueueFamilyProperties> queues(qCount);
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &qCount, queues.data());
        for (uint32_t i = 0; i < qCount; i++) {
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(dev, i, mSurface, &present);
            if ((queues[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) {
                mPhysicalDevice = dev;
                mQueueFamily = i;
                break;
            }
        }
        if (mPhysicalDevice != VK_NULL_HANDLE) {
            break;
        }
    }
    if (mPhysicalDevice == VK_NULL_HANDLE) {
        SPDLOG_ERROR("Vulkan: no device with graphics+present support");
        return false;
    }
    vkGetPhysicalDeviceProperties(mPhysicalDevice, &mDeviceProps);
    SPDLOG_INFO("Vulkan device: {} (vendor {:#x}, device {:#x}, driver {:#x}, API {}.{}.{})",
                mDeviceProps.deviceName, mDeviceProps.vendorID, mDeviceProps.deviceID, mDeviceProps.driverVersion,
                VK_VERSION_MAJOR(mDeviceProps.apiVersion), VK_VERSION_MINOR(mDeviceProps.apiVersion),
                VK_VERSION_PATCH(mDeviceProps.apiVersion));
    if (mDeviceProps.apiVersion < VK_API_VERSION_1_1) {
        SPDLOG_ERROR("Vulkan: device API version below 1.1; backend unavailable");
        return false;
    }
    // D32_SFLOAT depth attachment support is not mandatory; pick the first
    // format the GPU actually supports for depth-stencil attachment use.
    {
        const VkFormat candidates[3] = { VK_FORMAT_D32_SFLOAT, VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D16_UNORM };
        mDepthFormat = VK_FORMAT_UNDEFINED;
        for (VkFormat candidate : candidates) {
            VkFormatProperties props = {};
            vkGetPhysicalDeviceFormatProperties(mPhysicalDevice, candidate, &props);
            if (props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
                mDepthFormat = candidate;
                break;
            }
        }
        if (mDepthFormat == VK_FORMAT_UNDEFINED) {
            SPDLOG_ERROR("Vulkan: no supported depth attachment format; backend unavailable");
            return false;
        }
        SPDLOG_INFO("Vulkan: depth format {}", (int)mDepthFormat);
    }

    // Device
    uint32_t devExtCount = 0;
    vkEnumerateDeviceExtensionProperties(mPhysicalDevice, nullptr, &devExtCount, nullptr);
    std::vector<VkExtensionProperties> devExts(devExtCount);
    vkEnumerateDeviceExtensionProperties(mPhysicalDevice, nullptr, &devExtCount, devExts.data());
    std::vector<const char*> enabledDevExts = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
    for (const auto& e : devExts) {
        if (strcmp(e.extensionName, "VK_KHR_portability_subset") == 0) {
            enabledDevExts.push_back("VK_KHR_portability_subset");
        }
        if (strcmp(e.extensionName, VK_KHR_SAMPLER_MIRROR_CLAMP_TO_EDGE_EXTENSION_NAME) == 0) {
            enabledDevExts.push_back(VK_KHR_SAMPLER_MIRROR_CLAMP_TO_EDGE_EXTENSION_NAME);
            mHasMirrorClampToEdge = true;
        }
    }

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = mQueueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;

    VkPhysicalDeviceFeatures supported = {};
    vkGetPhysicalDeviceFeatures(mPhysicalDevice, &supported);
    VkPhysicalDeviceFeatures features = {};
    features.sampleRateShading = supported.sampleRateShading;

    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)enabledDevExts.size();
    dci.ppEnabledExtensionNames = enabledDevExts.data();
    dci.pEnabledFeatures = &features;
    if (vkCreateDevice(mPhysicalDevice, &dci, nullptr, &mDevice) != VK_SUCCESS) {
        SPDLOG_ERROR("Vulkan: vkCreateDevice failed");
        return false;
    }
    vkGetDeviceQueue(mDevice, mQueueFamily, 0, &mQueue);

    // Descriptor set layouts + pipeline layout
    {
        VkDescriptorSetLayoutBinding set0Bindings[2] = {};
        for (uint32_t i = 0; i < 2; i++) {
            set0Bindings[i].binding = i;
            set0Bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
            set0Bindings[i].descriptorCount = 1;
            set0Bindings[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        }
        VkDescriptorSetLayoutCreateInfo l0 = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        l0.bindingCount = 2;
        l0.pBindings = set0Bindings;
        VK_CHECK(vkCreateDescriptorSetLayout(mDevice, &l0, nullptr, &mSet0Layout));

        VkDescriptorSetLayoutBinding set1Bindings[SHADER_MAX_TEXTURES] = {};
        for (uint32_t i = 0; i < SHADER_MAX_TEXTURES; i++) {
            set1Bindings[i].binding = i;
            set1Bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            set1Bindings[i].descriptorCount = 1;
            set1Bindings[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        }
        VkDescriptorSetLayoutCreateInfo l1 = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        l1.bindingCount = SHADER_MAX_TEXTURES;
        l1.pBindings = set1Bindings;
        VK_CHECK(vkCreateDescriptorSetLayout(mDevice, &l1, nullptr, &mSet1Layout));

        VkDescriptorSetLayout layouts[2] = { mSet0Layout, mSet1Layout };
        VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        pli.setLayoutCount = 2;
        pli.pSetLayouts = layouts;
        VK_CHECK(vkCreatePipelineLayout(mDevice, &pli, nullptr, &mPipelineLayout));

        // Persistent pipeline cache, keyed by GPU identity via CacheDir().
        std::vector<uint8_t> cacheData;
        VkReadFile(CacheDir() + "/vk_pipelines.bin", cacheData);
        VkPipelineCacheCreateInfo pcci = { VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
        pcci.initialDataSize = cacheData.size();
        pcci.pInitialData = cacheData.empty() ? nullptr : cacheData.data();
        if (vkCreatePipelineCache(mDevice, &pcci, nullptr, &mPipelineCache) != VK_SUCCESS) {
            pcci.initialDataSize = 0;
            pcci.pInitialData = nullptr;
            vkCreatePipelineCache(mDevice, &pcci, nullptr, &mPipelineCache);
        }
        SPDLOG_INFO("Vulkan: pipeline cache loaded ({} bytes)", cacheData.size());
    }

    // Per-frame slots
    // Initial sizes; a slot whose frame needs more grows its rings (GrowVertexRing,
    // GrowUniformRing) instead of dropping draws. 16 MB of vertices holds about
    // 120k fully featured triangles; vanilla scenes stay well under 4 MB.
    mVertexRingCapacity = 16 * 1024 * 1024;
    mUniformRingCapacity = 8 * 1024 * 1024;
    for (uint32_t i = 0; i < VK_FRAMES_IN_FLIGHT; i++) {
        FrameSlot& slot = mFrames[i];

        VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        cpi.queueFamilyIndex = mQueueFamily;
        cpi.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        VK_CHECK(vkCreateCommandPool(mDevice, &cpi, nullptr, &slot.commandPool));

        VkDescriptorPoolSize poolSizes[2] = {
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16384 * SHADER_MAX_TEXTURES },
            // set 0 takes 2; GrowUniformRing allocates a new set 0 per growth
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2 * 8 },
        };
        VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        dpi.maxSets = 16384;
        dpi.poolSizeCount = 2;
        dpi.pPoolSizes = poolSizes;
        VK_CHECK(vkCreateDescriptorPool(mDevice, &dpi, nullptr, &slot.descriptorPool));

        VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        VK_CHECK(vkCreateFence(mDevice, &fci, nullptr, &slot.fence));
        VkSemaphoreCreateInfo sci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        VK_CHECK(vkCreateSemaphore(mDevice, &sci, nullptr, &slot.imageAvailable));
        VK_CHECK(vkCreateSemaphore(mDevice, &sci, nullptr, &slot.renderFinished));

        CreateBuffer(mVertexRingCapacity, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, slot.vertexBuffer,
                     slot.vertexMemory, &slot.vertexMapped);
        CreateBuffer(mUniformRingCapacity, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, slot.uniformBuffer,
                     slot.uniformMemory, &slot.uniformMapped);
        slot.vertexCapacity = mVertexRingCapacity;
        slot.uniformCapacity = mUniformRingCapacity;
        slot.stagingCapacity = 32 * 1024 * 1024;
        CreateBuffer(slot.stagingCapacity, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, slot.stagingBuffer,
                     slot.stagingMemory, &slot.stagingMapped);

        // The set 0 descriptor binds the slot's uniform ring at offset 0 with
        // per-draw dynamic offsets. One set per slot, written once.
        VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        dsa.descriptorPool = slot.descriptorPool;
        dsa.descriptorSetCount = 1;
        dsa.pSetLayouts = &mSet0Layout;
        VK_CHECK(vkAllocateDescriptorSets(mDevice, &dsa, &slot.set0));

        VkDescriptorBufferInfo bufferInfos[2];
        VkWriteDescriptorSet writes[2] = {};
        const VkDeviceSize ranges[2] = { sizeof(VulkanFrameUniforms), sizeof(VulkanDrawUniforms) };
        for (uint32_t b = 0; b < 2; b++) {
            bufferInfos[b] = { slot.uniformBuffer, 0, ranges[b] };
            writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[b].dstSet = slot.set0;
            writes[b].dstBinding = b;
            writes[b].descriptorCount = 1;
            writes[b].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
            writes[b].pBufferInfo = &bufferInfos[b];
        }
        vkUpdateDescriptorSets(mDevice, 2, writes, 0, nullptr);
    }

    // 1x1 white dummy texture for unused sampler slots
    {
        CreateImage(1, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, mDummyTexture.image,
                    mDummyTexture.memory);
        mDummyTexture.view = CreateImageView(mDummyTexture.image, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        mDummyTexture.sampler = GetSampler(false, G_TX_WRAP, G_TX_WRAP);

        VkCommandBuffer cmd = BeginOneShot();
        TransitionToGeneral(cmd, mDummyTexture.image, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        VkClearColorValue white = { { 1.0f, 1.0f, 1.0f, 1.0f } };
        VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vkCmdClearColorImage(cmd, mDummyTexture.image, VK_IMAGE_LAYOUT_GENERAL, &white, 1, &range);
        FullBarrier(cmd);
        EndOneShot(cmd);
    }

    mDeviceReady = true;

    // Initial swapchain
    int dw = 0, dh = 0;
    SDL_Vulkan_GetDrawableSize(window, &dw, &dh);
    if (!CreateSwapchain((uint32_t)dw, (uint32_t)dh)) {
        SPDLOG_ERROR("Vulkan: initial swapchain creation failed");
        return false;
    }

    // ImGui (function pointers loaded dynamically, same as the backend)
    if (!ImGui_ImplVulkan_LoadFunctions(
            VK_API_VERSION_1_1,
            [](const char* name, void* userData) {
                return vkGetInstanceProcAddr(static_cast<VkInstance>(userData), name);
            },
            mInstance)) {
        SPDLOG_ERROR("Vulkan: ImGui_ImplVulkan_LoadFunctions failed");
        return false;
    }
    ImGui_ImplVulkan_InitInfo info = {};
    info.ApiVersion = VK_API_VERSION_1_1;
    info.Instance = mInstance;
    info.PhysicalDevice = mPhysicalDevice;
    info.Device = mDevice;
    info.QueueFamily = mQueueFamily;
    info.Queue = mQueue;
    info.RenderPass = GetRenderPass(1, true);
    info.MinImageCount = 2;
    info.ImageCount = (uint32_t)mSwapchainImages.size();
    info.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    info.DescriptorPoolSize = 512;
    if (!ImGui_ImplVulkan_Init(&info)) {
        SPDLOG_ERROR("Vulkan: ImGui_ImplVulkan_Init failed");
        return false;
    }
    mImGuiInitialized = true;
    gActiveVkApi = this;
    return true;
}

void GfxRenderingAPIVK::ShutdownImGui() {
    SavePipelineCache();
    if (gActiveVkApi == this) {
        gActiveVkApi = nullptr;
    }
    if (mImGuiInitialized) {
        vkDeviceWaitIdle(mDevice);
        ImGui_ImplVulkan_Shutdown();
        mImGuiInitialized = false;
    }
}

void GfxRenderingAPIVK::CollectGarbage(FrameSlot& slot) {
    for (auto& [img, mem] : slot.garbageImages) {
        vkDestroyImage(mDevice, img, nullptr);
        vkFreeMemory(mDevice, mem, nullptr);
    }
    slot.garbageImages.clear();
    for (VkImageView view : slot.garbageViews) {
        vkDestroyImageView(mDevice, view, nullptr);
    }
    slot.garbageViews.clear();
    for (VkBuffer buf : slot.garbageBuffers) {
        vkDestroyBuffer(mDevice, buf, nullptr);
    }
    slot.garbageBuffers.clear();
    for (VkDeviceMemory mem : slot.garbageMemory) {
        vkFreeMemory(mDevice, mem, nullptr);
    }
    slot.garbageMemory.clear();
    for (VkFramebuffer fb : slot.garbageFramebuffers) {
        vkDestroyFramebuffer(mDevice, fb, nullptr);
    }
    slot.garbageFramebuffers.clear();
    for (VkPipeline pipeline : slot.garbagePipelines) {
        vkDestroyPipeline(mDevice, pipeline, nullptr);
    }
    slot.garbagePipelines.clear();
    for (VkShaderModule module : slot.garbageShaderModules) {
        vkDestroyShaderModule(mDevice, module, nullptr);
    }
    slot.garbageShaderModules.clear();
    for (VkDescriptorSet set : slot.garbageImGuiSets) {
        ImGui_ImplVulkan_RemoveTexture(set);
    }
    slot.garbageImGuiSets.clear();
}

void GfxRenderingAPIVK::WriteSet0(FrameSlot& slot) {
    VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dsa.descriptorPool = slot.descriptorPool;
    dsa.descriptorSetCount = 1;
    dsa.pSetLayouts = &mSet0Layout;
    VK_CHECK(vkAllocateDescriptorSets(mDevice, &dsa, &slot.set0));

    VkDescriptorBufferInfo bufferInfos[2];
    VkWriteDescriptorSet writes[2] = {};
    const VkDeviceSize ranges[2] = { sizeof(VulkanFrameUniforms), sizeof(VulkanDrawUniforms) };
    for (uint32_t b = 0; b < 2; b++) {
        bufferInfos[b] = { slot.uniformBuffer, 0, ranges[b] };
        writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[b].dstSet = slot.set0;
        writes[b].dstBinding = b;
        writes[b].descriptorCount = 1;
        writes[b].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        writes[b].pBufferInfo = &bufferInfos[b];
    }
    vkUpdateDescriptorSets(mDevice, 2, writes, 0, nullptr);
}

bool GfxRenderingAPIVK::TryCreateHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& buffer,
                                            VkDeviceMemory& memory, uint8_t** mapped) {
    buffer = VK_NULL_HANDLE;
    memory = VK_NULL_HANDLE;
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(mDevice, &bi, nullptr, &buffer) != VK_SUCCESS) {
        buffer = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(mDevice, buffer, &req);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = req.size;
    ai.memoryTypeIndex =
        FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (vkAllocateMemory(mDevice, &ai, nullptr, &memory) != VK_SUCCESS) {
        vkDestroyBuffer(mDevice, buffer, nullptr);
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        return false;
    }
    if (vkBindBufferMemory(mDevice, buffer, memory, 0) != VK_SUCCESS ||
        vkMapMemory(mDevice, memory, 0, VK_WHOLE_SIZE, 0, (void**)mapped) != VK_SUCCESS) {
        vkDestroyBuffer(mDevice, buffer, nullptr);
        vkFreeMemory(mDevice, memory, nullptr);
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

// The vertex ring of the frame being recorded is full: replace it with one twice the
// size. Draws already recorded keep reading the old buffer, which goes to the slot's
// garbage and is freed once this slot's fence has signalled (CollectGarbage).
bool GfxRenderingAPIVK::GrowVertexRing(FrameSlot& slot, size_t needed) {
    static constexpr size_t kMaxVertexRing = 256 * 1024 * 1024;
    size_t capacity = std::max<size_t>(slot.vertexCapacity, 1024 * 1024);
    while (capacity < needed + mVertexRingOffset || capacity <= slot.vertexCapacity) {
        capacity *= 2;
    }
    capacity = std::max(capacity, needed);
    if (capacity > kMaxVertexRing) {
        return false;
    }
    VkBuffer buffer;
    VkDeviceMemory memory;
    uint8_t* mapped = nullptr;
    if (!TryCreateHostBuffer(capacity, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, buffer, memory, &mapped)) {
        SPDLOG_ERROR("Vulkan: could not grow the vertex ring to {} MB", capacity >> 20);
        return false;
    }
    slot.garbageBuffers.push_back(slot.vertexBuffer);
    slot.garbageMemory.push_back(slot.vertexMemory);
    SPDLOG_INFO("Vulkan: vertex ring {} MB -> {} MB (this frame: {} KB so far)", slot.vertexCapacity >> 20,
                capacity >> 20, mVertexRingOffset >> 10);
    slot.vertexBuffer = buffer;
    slot.vertexMemory = memory;
    slot.vertexMapped = mapped;
    slot.vertexCapacity = capacity;
    mVertexRingOffset = 0;
    return true;
}

// As GrowVertexRing, for the uniform ring; set 0 points at the ring, so it is
// re-created and every framebuffer re-binds it and re-pushes its uniform blocks.
bool GfxRenderingAPIVK::GrowUniformRing(FrameSlot& slot, size_t needed) {
    static constexpr size_t kMaxUniformRing = 128 * 1024 * 1024;
    size_t capacity = slot.uniformCapacity * 2;
    while (capacity < needed) {
        capacity *= 2;
    }
    if (capacity > kMaxUniformRing) {
        return false;
    }
    VkBuffer buffer;
    VkDeviceMemory memory;
    uint8_t* mapped = nullptr;
    if (!TryCreateHostBuffer(capacity, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, buffer, memory, &mapped)) {
        SPDLOG_ERROR("Vulkan: could not grow the uniform ring to {} MB", capacity >> 20);
        return false;
    }
    slot.garbageBuffers.push_back(slot.uniformBuffer);
    slot.garbageMemory.push_back(slot.uniformMemory);
    SPDLOG_INFO("Vulkan: uniform ring {} MB -> {} MB", slot.uniformCapacity >> 20, capacity >> 20);
    slot.uniformBuffer = buffer;
    slot.uniformMemory = memory;
    slot.uniformMapped = mapped;
    slot.uniformCapacity = capacity;
    mUniformRingOffset = 0;
    WriteSet0(slot);
    mFrameUniformOffset = UINT32_MAX;
    mDrawUniformOffset = UINT32_MAX;
    for (auto& fb : mFramebuffers) {
        for (uint32_t i = 0; i < 2; i++) {
            fb.mLastSet0Offsets[i] = UINT32_MAX;
        }
    }
    return true;
}

void GfxRenderingAPIVK::NewFrame() {
    if (!mDeviceReady) {
        return;
    }
    mFrameCounter++;
    FrameSlot& slot = mFrames[mFrameSlot];

    if (slot.fenceInFlight) {
        VK_CHECK(vkWaitForFences(mDevice, 1, &slot.fence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(mDevice, 1, &slot.fence));
        slot.fenceInFlight = false;
    }
    CollectGarbage(slot);
    // vkResetCommandPool recycles but does not free: without this every frame's
    // command buffers stay allocated and the pool grows until allocation fails
    // (vkBeginCommandBuffer -1 / vkEndCommandBuffer -2 after a few hours).
    if (!slot.commandBuffers.empty()) {
        vkFreeCommandBuffers(mDevice, slot.commandPool, (uint32_t)slot.commandBuffers.size(),
                             slot.commandBuffers.data());
        slot.commandBuffers.clear();
    }
    VK_CHECK(vkResetCommandPool(mDevice, slot.commandPool, 0));
    VK_CHECK(vkResetDescriptorPool(mDevice, slot.descriptorPool, 0));

    // Re-create the static set 0 (pool reset destroyed it)
    WriteSet0(slot);

    mFrameVertexBytes = 0;
    mVertexRingOffset = 0;
    mUniformRingOffset = 0;
    mStagingOffset = 0;
    mUploadCmd = VK_NULL_HANDLE;
    mFrameUniformOffset = UINT32_MAX;
    mDrawUniformOffset = UINT32_MAX;
    mFrameUniformsDirty = true;
    mImageAcquired = false;

    if (!mSurfaceValid || mSurface == VK_NULL_HANDLE) {
        // Backgrounded (Android): record nothing, present nothing. But if
        // the window is shown again (resume raced the SDL foreground
        // event, or surface creation failed once), retry the restore
        // instead of staying black forever.
        const Uint32 windowFlags = SDL_GetWindowFlags(mWindow);
        if ((windowFlags & SDL_WINDOW_SHOWN) && !(windowFlags & SDL_WINDOW_MINIMIZED)) {
            OnSurfaceRestored();
        }
        if (!mSurfaceValid || mSurface == VK_NULL_HANDLE) {
            mFrameActive = false;
            ImGui_ImplVulkan_NewFrame();
            return;
        }
    }

    // Swapchain housekeeping
    int dw = 0, dh = 0;
    SDL_Vulkan_GetDrawableSize(mWindow, &dw, &dh);
    if (dw <= 0 || dh <= 0) {
        mFrameActive = false;
        ImGui_ImplVulkan_NewFrame();
        return;
    }
    // Compare against the drawable size the swapchain was built for, not
    // the image extent: with a rotated surface the two legitimately differ,
    // and comparing extent recreated the swapchain (device-wait-idle +
    // destroy) every single frame.
    if (mSwapchainNeedsRecreate || mSwapchain == VK_NULL_HANDLE || (uint32_t)dw != mSwapchainDrawableExtent.width ||
        (uint32_t)dh != mSwapchainDrawableExtent.height) {
        if (!CreateSwapchain((uint32_t)dw, (uint32_t)dh)) {
            mFrameActive = false;
            ImGui_ImplVulkan_NewFrame();
            return;
        }
    }

    // Bounded wait: an infinite acquire on a dead surface/present queue
    // hangs the main thread into an ANR with no log line.
    VkResult acquire = vkAcquireNextImageKHR(mDevice, mSwapchain, 1000000000ull, slot.imageAvailable,
                                             VK_NULL_HANDLE, &mSwapchainImageIndex);
    if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
        // On error the semaphore is not signaled, so re-acquiring with it is
        // safe. VK_SUBOPTIMAL_KHR is a success (semaphore signaled): keep the
        // image and let present trigger the recreate instead.
        if (CreateSwapchain((uint32_t)dw, (uint32_t)dh)) {
            acquire = vkAcquireNextImageKHR(mDevice, mSwapchain, 1000000000ull, slot.imageAvailable,
                                            VK_NULL_HANDLE, &mSwapchainImageIndex);
        }
    }
    // VK_SUBOPTIMAL_KHR alone must NOT trigger a recreate: with
    // preTransform=IDENTITY on a rotated surface it is reported every
    // frame permanently, and recreating on it meant device-wait-idle +
    // swapchain destroy/recreate per frame (glitch, then the driver
    // giving up to the home screen). Only OUT_OF_DATE (handled above)
    // or a real drawable-size change recreates.
    if (acquire != VK_SUCCESS && acquire != VK_SUBOPTIMAL_KHR) {
        SPDLOG_ERROR("Vulkan: vkAcquireNextImageKHR failed ({})", (int)acquire);
        mFrameActive = false;
        ImGui_ImplVulkan_NewFrame();
        if (acquire == VK_ERROR_SURFACE_LOST_KHR) {
            // The surface itself is gone: recreating a swapchain on it
            // would query caps on a dead surface. Tear down and let the
            // foreground retry below rebuild surface+swapchain.
            OnSurfaceLost();
        } else {
            mSwapchainNeedsRecreate = true;
        }
        return;
    }
    if (mSwapchainImageIndex >= mSwapchainImages.size() ||
        mSwapchainImageIndex >= mSwapchainFramebuffers.size()) {
        SPDLOG_ERROR("Vulkan: acquired image index {} out of range ({} images)", mSwapchainImageIndex,
                     mSwapchainImages.size());
        mSwapchainNeedsRecreate = true;
        mFrameActive = false;
        ImGui_ImplVulkan_NewFrame();
        return;
    }
    mImageAcquired = true;

    // fb 0's texture aliases the acquired swapchain image
    if (!mFramebuffers.empty()) {
        TextureDataVK& tex = mTextures[mFramebuffers[0].mTextureId];
        tex.view = mSwapchainViews[mSwapchainImageIndex];
        tex.image = mSwapchainImages[mSwapchainImageIndex];
        tex.width = mSwapchainExtent.width;
        tex.height = mSwapchainExtent.height;
        mFramebuffers[0].mFramebuffer = mSwapchainFramebuffers[mSwapchainImageIndex];
    }

    mFrameActive = true;
    ImGui_ImplVulkan_NewFrame();
}

void GfxRenderingAPIVK::RenderDrawData(ImDrawData* drawData) {
    if (!mFrameActive || !mImageAcquired) {
        return;
    }
    EnsurePassActive(0);
    FramebufferVK& fb = mFramebuffers[0];
    if (!fb.mPassActive || fb.mCommandBuffer == VK_NULL_HANDLE) {
        return;
    }
    ImGui_ImplVulkan_RenderDrawData(drawData, fb.mCommandBuffer);
    // ImGui leaves arbitrary pipeline/descriptor/viewport state behind
    fb.mLastPipeline = VK_NULL_HANDLE;
    fb.mLastShaderProgram = nullptr;
    for (uint32_t i = 0; i < 2; i++) {
        fb.mLastSet0Offsets[i] = UINT32_MAX;
    }
    for (int i = 0; i < SHADER_MAX_TEXTURES; i++) {
        fb.mLastBoundViews[i] = nullptr;
        fb.mLastBoundSamplers[i] = nullptr;
    }
    vkCmdSetViewport(fb.mCommandBuffer, 0, 1, &fb.mViewport);
    vkCmdSetScissor(fb.mCommandBuffer, 0, 1, &fb.mScissor);
}

// MARK: - GfxRenderingAPI implementation

const char* GfxRenderingAPIVK::GetName() {
    return "Vulkan";
}

int GfxRenderingAPIVK::GetMaxTextureSize() {
    return mDeviceReady ? (int)mDeviceProps.limits.maxImageDimension2D : 8192;
}

GfxClipParameters GfxRenderingAPIVK::GetClipParameters() {
    // Same conventions as Metal: z in 0..1, no VS-side y inversion (the
    // negative viewport gives the framebuffer the same orientation).
    return { true, false };
}

void GfxRenderingAPIVK::Init() {
    if (!mDeviceReady) {
        SPDLOG_ERROR("Vulkan: Init called without a ready device (VulkanInit failed earlier)");
        // Still create the bookkeeping entries so later calls stay in bounds;
        // draws are dropped while mFrameActive is false.
        mTextures.resize(1);
        mFramebuffers.resize(1);
        return;
    }
    // fb 0 represents the swapchain
    CreateFramebuffer();
    RebuildScreenFramebuffer();
}

void GfxRenderingAPIVK::UnloadShader(ShaderProgram* oldPrg) {
}

void GfxRenderingAPIVK::LoadShader(ShaderProgram* newPrg) {
    mShaderProgram = (ShaderProgramVK*)newPrg;
}

void GfxRenderingAPIVK::ClearShaderCache() {
    for (auto& [key, prg] : mShaderProgramPool) {
        prg.markedForDeletion = true;
    }
}


ShaderProgram* GfxRenderingAPIVK::CreateAndLoadNewShader(uint64_t shaderId0, uint64_t shaderId1) {
    CCFeatures cc_features;
    gfx_cc_get_features(shaderId0, shaderId1, &cc_features);

    std::string vsSource = BuildVulkanShader(cc_features, true, mCurrentFilterMode == FILTER_THREE_POINT, mSrgbMode);
    std::string fsSource = BuildVulkanShader(cc_features, false, mCurrentFilterMode == FILTER_THREE_POINT, mSrgbMode);

    std::vector<uint32_t> vsSpirv = CompileGlslToSpirv(vsSource, true);
    std::vector<uint32_t> fsSpirv = CompileGlslToSpirv(fsSource, false);

    ShaderProgramVK* prg = &mShaderProgramPool[std::make_pair(shaderId0, shaderId1)];
    prg->shader_id0 = shaderId0;
    prg->shader_id1 = shaderId1;
    prg->usedTextures[0] = cc_features.usedTextures[0];
    prg->usedTextures[1] = cc_features.usedTextures[1];
    prg->usedTextures[2] = cc_features.used_masks[0];
    prg->usedTextures[3] = cc_features.used_masks[1];
    prg->usedTextures[4] = cc_features.used_blend[0];
    prg->usedTextures[5] = cc_features.used_blend[1];
    prg->numInputs = cc_features.numInputs;
    prg->markedForDeletion = false;
    prg->pipelines.clear();

    VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smci.codeSize = vsSpirv.size() * sizeof(uint32_t);
    smci.pCode = vsSpirv.data();
    VK_CHECK(vkCreateShaderModule(mDevice, &smci, nullptr, &prg->vs));
    smci.codeSize = fsSpirv.size() * sizeof(uint32_t);
    smci.pCode = fsSpirv.data();
    VK_CHECK(vkCreateShaderModule(mDevice, &smci, nullptr, &prg->fs));

    // Vertex layout: the interpreter's CPU packing order (same as OpenGL),
    // with the fixed locations declared in shaders/vulkan/default.shader.glsl.
    uint32_t offset = 0;
    uint32_t count = 0;
    auto addAttrib = [&](uint32_t location, uint32_t floats) {
        VkFormat format = floats == 4   ? VK_FORMAT_R32G32B32A32_SFLOAT
                          : floats == 3 ? VK_FORMAT_R32G32B32_SFLOAT
                          : floats == 2 ? VK_FORMAT_R32G32_SFLOAT
                                        : VK_FORMAT_R32_SFLOAT;
        prg->attribs[count++] = { location, 0, format, offset };
        offset += floats * 4;
    };
    addAttrib(0, 4); // aVtxPos (clip space, CPU-transformed)
    for (int i = 0; i < 2; i++) {
        if (cc_features.usedTextures[i]) {
            addAttrib(1 + i * 3, 2); // aTexCoord{i}
            if (cc_features.clamp[i][0]) {
                addAttrib(2 + i * 3, 1); // aTexClampS{i}
            }
            if (cc_features.clamp[i][1]) {
                addAttrib(3 + i * 3, 1); // aTexClampT{i}
            }
        }
    }
    if (cc_features.opt_fog) {
        addAttrib(7, 4); // aFog
    }
    if (cc_features.opt_grayscale) {
        addAttrib(8, 4); // aGrayscaleColor
    }
    for (int i = 0; i < cc_features.numInputs; i++) {
        addAttrib(9 + i, cc_features.opt_alpha ? 4 : 3); // aInput{i+1}
    }
    prg->attribCount = count;
    prg->numFloats = offset / 4;

    LoadShader((ShaderProgram*)prg);
    return (ShaderProgram*)prg;
}

ShaderProgram* GfxRenderingAPIVK::LookupShader(uint64_t shaderId0, uint64_t shaderId1) {
    auto it = mShaderProgramPool.find(std::make_pair(shaderId0, shaderId1));
    if (it == mShaderProgramPool.end()) {
        return nullptr;
    }
    if (it->second.markedForDeletion) {
        // Pipelines/modules may already be recorded into this frame's (or an
        // in-flight frame's) command buffers; vkDeviceWaitIdle only covers
        // submitted work. Defer destruction to the current slot's garbage,
        // freed after that slot's fence signals.
        FrameSlot& slot = mFrames[mFrameSlot];
        for (auto& [key, pipeline] : it->second.pipelines) {
            if (pipeline != VK_NULL_HANDLE) {
                slot.garbagePipelines.push_back(pipeline);
            }
        }
        if (it->second.vs != VK_NULL_HANDLE) {
            slot.garbageShaderModules.push_back(it->second.vs);
        }
        if (it->second.fs != VK_NULL_HANDLE) {
            slot.garbageShaderModules.push_back(it->second.fs);
        }
        mShaderProgramPool.erase(it);
        return nullptr;
    }
    return (ShaderProgram*)&it->second;
}

void GfxRenderingAPIVK::ShaderGetInfo(ShaderProgram* prg, uint8_t* numInputs, bool usedTextures[2]) {
    ShaderProgramVK* p = (ShaderProgramVK*)prg;
    *numInputs = p->numInputs;
    usedTextures[0] = p->usedTextures[0];
    usedTextures[1] = p->usedTextures[1];
}

uint32_t GfxRenderingAPIVK::NewTexture() {
    mTextures.resize(mTextures.size() + 1);
    return (uint32_t)(mTextures.size() - 1);
}

void GfxRenderingAPIVK::DestroyTextureData(TextureDataVK& tex, bool deferred) {
    if (tex.isSwapchainAlias) {
        return;
    }
    if (tex.imguiSet != VK_NULL_HANDLE) {
        // RemoveTexture frees the descriptor set immediately; defer it with
        // the image so in-flight ImGui draws never reference a freed set.
        if (deferred) {
            mFrames[mFrameSlot].garbageImGuiSets.push_back(tex.imguiSet);
        } else {
            ImGui_ImplVulkan_RemoveTexture(tex.imguiSet);
        }
        tex.imguiSet = VK_NULL_HANDLE;
    }
    if (tex.view != VK_NULL_HANDLE) {
        if (deferred) {
            FrameSlot& slot = mFrames[mFrameSlot];
            slot.garbageViews.push_back(tex.view);
            slot.garbageImages.push_back({ tex.image, tex.memory });
        } else {
            vkDestroyImageView(mDevice, tex.view, nullptr);
            vkDestroyImage(mDevice, tex.image, nullptr);
            vkFreeMemory(mDevice, tex.memory, nullptr);
        }
    }
    tex.view = VK_NULL_HANDLE;
    tex.image = VK_NULL_HANDLE;
    tex.memory = VK_NULL_HANDLE;
}

void GfxRenderingAPIVK::DeleteTexture(uint32_t texId) {
    if (texId < mTextures.size()) {
        DestroyTextureData(mTextures[texId], true);
    }
}

void GfxRenderingAPIVK::SelectTexture(int tile, uint32_t textureId) {
    if (tile < 0 || tile >= SHADER_MAX_TEXTURES) {
        return;
    }
    mCurrentTile = tile;
    mCurrentTextureIds[tile] = textureId;
}

void GfxRenderingAPIVK::UploadTexture(const uint8_t* rgba32Buf, uint32_t width, uint32_t height) {
    mLastUploadSizeBytes = 0;
    if (width == 0 || height == 0 || !mDeviceReady) {
        return;
    }
    if (mCurrentTextureIds[mCurrentTile] >= mTextures.size()) {
        SPDLOG_ERROR("Vulkan: UploadTexture with no texture selected on tile {}", mCurrentTile);
        return;
    }
    TextureDataVK& tex = mTextures[mCurrentTextureIds[mCurrentTile]];
    if (tex.isSwapchainAlias) {
        SPDLOG_ERROR("Vulkan: UploadTexture into the swapchain alias ignored");
        return;
    }

    bool oneShot = !mFrameActive;
    VkCommandBuffer cmd;
    if (oneShot) {
        // The slot's staging buffer/pool may still be read by an in-flight
        // frame; wait its fence before overwriting staging memory.
        FrameSlot& waitSlot = mFrames[mFrameSlot];
        if (waitSlot.fenceInFlight) {
            vkWaitForFences(mDevice, 1, &waitSlot.fence, VK_TRUE, UINT64_MAX);
        }
        cmd = BeginOneShot();
    } else {
        EnsureUploadCmd();
        cmd = mUploadCmd;
    }

    // Version the texture when it was bound recently: overwriting the same
    // image races sampling in frames still in flight (no cross-submit
    // dependency covers it), which corrupts textures on tile-based GPUs.
    bool recentlyBound = tex.image != VK_NULL_HANDLE && mFrameCounter <= tex.lastBoundFrame + VK_FRAMES_IN_FLIGHT;
    if (tex.image == VK_NULL_HANDLE || tex.width != width || tex.height != height || recentlyBound) {
        DestroyTextureData(tex, true);
        if (!CreateImage(width, height, 1, VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_R8G8B8A8_UNORM,
                         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, tex.image, tex.memory)) {
            tex.width = 0;
            tex.height = 0;
            if (oneShot) {
                EndOneShot(cmd);
            }
            return;
        }
        tex.view = CreateImageView(tex.image, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        tex.width = width;
        tex.height = height;
        TransitionToGeneral(cmd, tex.image, VK_IMAGE_ASPECT_COLOR_BIT, 1);
    }

    size_t dataSize = (size_t)width * height * 4;
    FrameSlot& slot = mFrames[mFrameSlot];
    if (oneShot) {
        if (dataSize > slot.stagingCapacity) {
            SPDLOG_ERROR("Vulkan: texture too large for staging ({} bytes)", dataSize);
            EndOneShot(cmd);
            return;
        }
        memcpy(slot.stagingMapped, rgba32Buf, dataSize);
    } else {
        if (mStagingOffset + dataSize > slot.stagingCapacity) {
            FlushUploads();
            EnsureUploadCmd();
            cmd = mUploadCmd;
            if (dataSize > slot.stagingCapacity) {
                SPDLOG_ERROR("Vulkan: texture too large for staging ({} bytes)", dataSize);
                return;
            }
        }
        memcpy(slot.stagingMapped + mStagingOffset, rgba32Buf, dataSize);
    }

    VkBufferImageCopy copy = {};
    copy.bufferOffset = oneShot ? 0 : mStagingOffset;
    copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    copy.imageExtent = { width, height, 1 };
    vkCmdCopyBufferToImage(cmd, slot.stagingBuffer, tex.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    FullBarrier(cmd);

    if (oneShot) {
        EndOneShot(cmd);
    } else {
        mStagingOffset += (dataSize + 255) & ~255ull;
    }
    mLastUploadSizeBytes = (uint32_t)dataSize;
}

void GfxRenderingAPIVK::SetSamplerParameters(int tile, bool linear_filter, uint32_t cms, uint32_t cmt) {
    if (!mDeviceReady || tile < 0 || tile >= SHADER_MAX_TEXTURES ||
        mCurrentTextureIds[tile] >= mTextures.size()) {
        return;
    }
    TextureDataVK& tex = mTextures[mCurrentTextureIds[tile]];
    tex.linear_filtering = linear_filter;
    tex.filtering = !linear_filter ? FILTER_LINEAR : FILTER_THREE_POINT;
    tex.sampler = GetSampler(linear_filter, cms, cmt);
}

void GfxRenderingAPIVK::SetCurrentPrimDepth(float depth) {
    if (depth != mCurrentPrimDepth) {
        mCurrentPrimDepth = depth;
        mPrimDepthDirty = true;
    }
}

void GfxRenderingAPIVK::SetDepthTestAndMask(bool depth_test, bool z_upd) {
    mCurrentDepthTest = depth_test;
    mCurrentDepthMask = z_upd;
}

void GfxRenderingAPIVK::SetZmodeDecal(bool decal) {
    mCurrentZmodeDecal = decal;
}

void GfxRenderingAPIVK::SetViewport(int x, int y, int width, int height) {
    if (mCurrentFramebuffer >= (int)mFramebuffers.size()) return;
    FramebufferVK& fb = mFramebuffers[mCurrentFramebuffer];
    // Negative-height viewport (VK_KHR_maintenance1, core 1.1) flips y so the
    // framebuffer ends up with the same orientation as Metal/GL.
    float top = (float)(mRenderTargetHeight - y - height);
    fb.mViewport.x = (float)x;
    fb.mViewport.y = top + (float)height;
    fb.mViewport.width = (float)width;
    fb.mViewport.height = -(float)height;
    fb.mViewport.minDepth = 0.0f;
    fb.mViewport.maxDepth = 1.0f;
    if (fb.mPassActive) {
        vkCmdSetViewport(fb.mCommandBuffer, 0, 1, &fb.mViewport);
    }
}

void GfxRenderingAPIVK::SetScissor(int x, int y, int width, int height) {
    if (mCurrentFramebuffer >= (int)mFramebuffers.size()) return;
    FramebufferVK& fb = mFramebuffers[mCurrentFramebuffer];
    TextureDataVK& tex = mTextures[fb.mTextureId];
    int32_t sx = std::max(0, std::min<int>(x, tex.width));
    int32_t sy = std::max(0, std::min<int>(mRenderTargetHeight - y - height, tex.height));
    fb.mScissor.offset = { sx, sy };
    fb.mScissor.extent = { (uint32_t)std::max(0, std::min<int>(width, (int)tex.width - sx)),
                           (uint32_t)std::max(0, std::min<int>(height, (int)tex.height - sy)) };
    if (fb.mPassActive) {
        vkCmdSetScissor(fb.mCommandBuffer, 0, 1, &fb.mScissor);
    }
}

void GfxRenderingAPIVK::SetUseAlpha(bool useAlpha) {
    // Same contract as OpenGL: the interpreter decides blending per draw
    // batch; it is part of the pipeline key.
    mUseAlpha = useAlpha;
}

// Lazily creates the pipeline for the current depth/cull/framebuffer state.
VkPipeline GfxRenderingAPIVK::GetPipelineForState(ShaderProgramVK* prg, FramebufferVK& fb) {
    // Derive the depth compare op the same way Metal does
    uint32_t compareSel; // 0 = ALWAYS, 1 = LESS, 2 = LEQUAL (same as OpenGL)
    if (!mCurrentDepthTest) {
        compareSel = 0;
    } else if (mCurrentZmodeDecal != 0) {
        compareSel = 2;
    } else {
        compareSel = 1;
    }
    // Culling stays on the CPU in this contract (interpreter), like OpenGL.
    bool depthBias = mCurrentZmodeDecal != 0;

    uint32_t key = fb.mMsaaLevel | ((fb.mHasDepthBuffer ? 1u : 0) << 4) | ((mCurrentDepthMask ? 1u : 0) << 5) |
                   (compareSel << 6) | ((depthBias ? 1u : 0) << 8) | ((mUseAlpha ? 1u : 0) << 9) |
                   ((mCurrentDepthTest ? 1u : 0) << 10);

    auto it = prg->pipelines.find(key);
    if (it != prg->pipelines.end()) {
        return it->second;
    }

    VkPipelineShaderStageCreateInfo stages[2] = {};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = prg->vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = prg->fs;
    stages[1].pName = "main";

    VkVertexInputBindingDescription binding = { 0, prg->numFloats * (uint32_t)sizeof(float),
                                                VK_VERTEX_INPUT_RATE_VERTEX };
    VkPipelineVertexInputStateCreateInfo vertexInput = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = prg->attribCount;
    vertexInput.pVertexAttributeDescriptions = prg->attribs;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly = {
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO
    };
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo raster = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;
    raster.depthBiasEnable = depthBias ? VK_TRUE : VK_FALSE;
    raster.depthClampEnable = VK_FALSE;

    VkPipelineMultisampleStateCreateInfo msaa = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    msaa.rasterizationSamples = (VkSampleCountFlagBits)fb.mMsaaLevel;

    VkPipelineDepthStencilStateCreateInfo depth = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    depth.depthTestEnable = fb.mHasDepthBuffer && (mCurrentDepthTest || mCurrentDepthMask) ? VK_TRUE : VK_FALSE;
    depth.depthWriteEnable = fb.mHasDepthBuffer && mCurrentDepthMask ? VK_TRUE : VK_FALSE;
    static const VkCompareOp compareOps[4] = { VK_COMPARE_OP_ALWAYS, VK_COMPARE_OP_LESS, VK_COMPARE_OP_LESS_OR_EQUAL,
                                               VK_COMPARE_OP_EQUAL };
    depth.depthCompareOp = compareOps[compareSel];

    VkPipelineColorBlendAttachmentState blendAttachment = {};
    blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                                     VK_COLOR_COMPONENT_A_BIT;
    if (mUseAlpha) {
        blendAttachment.blendEnable = VK_TRUE;
        blendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        blendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
        blendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        blendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;
    }

    VkPipelineColorBlendStateCreateInfo blend = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    blend.attachmentCount = 1;
    blend.pAttachments = &blendAttachment;

    static const VkDynamicState dynamicStates[3] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                                     VK_DYNAMIC_STATE_DEPTH_BIAS };
    VkPipelineDynamicStateCreateInfo dynamic = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    dynamic.dynamicStateCount = 3;
    dynamic.pDynamicStates = dynamicStates;

    VkGraphicsPipelineCreateInfo pci = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
    pci.stageCount = 2;
    pci.pStages = stages;
    pci.pVertexInputState = &vertexInput;
    pci.pInputAssemblyState = &inputAssembly;
    pci.pViewportState = &viewportState;
    pci.pRasterizationState = &raster;
    pci.pMultisampleState = &msaa;
    pci.pDepthStencilState = &depth;
    pci.pColorBlendState = &blend;
    pci.pDynamicState = &dynamic;
    pci.layout = mPipelineLayout;
    pci.renderPass = GetRenderPass(fb.mMsaaLevel, fb.mHasDepthBuffer);
    pci.subpass = 0;

    VkPipeline pipeline = VK_NULL_HANDLE;
    VkResult res = vkCreateGraphicsPipelines(mDevice, mPipelineCache, 1, &pci, nullptr, &pipeline);
    mPipelineCacheDirty = true;
    mPipelineCacheLastChange = SDL_GetTicks64();
    if (res != VK_SUCCESS) {
        SPDLOG_ERROR("Vulkan: pipeline creation failed ({}) for shader {:x}/{:x}", (int)res, prg->shader_id0,
                     prg->shader_id1);
        return VK_NULL_HANDLE; // do not cache the failure forever
    }
    prg->pipelines[key] = pipeline;
    return pipeline;
}

void GfxRenderingAPIVK::WriteDrawUniformsIfDirty() {
    FrameSlot& slot = mFrames[mFrameSlot];
    const uint32_t align = std::max<uint32_t>(256, (uint32_t)mDeviceProps.limits.minUniformBufferOffsetAlignment);

    const size_t worst = 2 * ((size_t)align + std::max(sizeof(mFrameUniforms), sizeof(mDrawUniforms)));
    if (mUniformRingOffset + worst > slot.uniformCapacity) {
        GrowUniformRing(slot, worst);
    }

    auto pushBlock = [&](const void* data, size_t size) -> uint32_t {
        size_t offset = (mUniformRingOffset + align - 1) & ~((size_t)align - 1);
        if (offset + size > slot.uniformCapacity) {
            static uint64_t sLastLog = 0;
            if (SDL_GetTicks64() - sLastLog > 1000) {
                sLastLog = SDL_GetTicks64();
                SPDLOG_ERROR("Vulkan: uniform ring overflow");
            }
            return 0;
        }
        memcpy(slot.uniformMapped + offset, data, size);
        mUniformRingOffset = offset + size;
        mUniformRingPeak = std::max(mUniformRingPeak, mUniformRingOffset);
        return (uint32_t)offset;
    };

    if (mFrameUniformsDirty || mFrameUniformOffset == UINT32_MAX) {
        mFrameUniformOffset = pushBlock(&mFrameUniforms, sizeof(mFrameUniforms));
        mFrameUniformsDirty = false;
    }

    // Per-draw values, mirroring GfxRenderingAPIOGL::SetPerDrawUniforms.
    bool drawChanged = mPrimDepthDirty || mDrawUniformOffset == UINT32_MAX;
    if (mDrawUniforms.primDepth != mCurrentPrimDepth) {
        mDrawUniforms.primDepth = mCurrentPrimDepth;
        drawChanged = true;
    }
    for (int i = 0; i < 2; i++) {
        int32_t w = 0, h = 0, f = FILTER_LINEAR;
        if (mCurrentTextureIds[i] < mTextures.size()) {
            static const TextureDataVK kEmptyTex;
        const TextureDataVK& tex = mCurrentTextureIds[i] < mTextures.size() ? mTextures[mCurrentTextureIds[i]] : kEmptyTex;
            w = (int32_t)tex.width;
            h = (int32_t)tex.height;
            f = (int32_t)tex.filtering;
        }
        if (mDrawUniforms.textureWidth[i] != w || mDrawUniforms.textureHeight[i] != h ||
            mDrawUniforms.textureFiltering[i] != f) {
            mDrawUniforms.textureWidth[i] = w;
            mDrawUniforms.textureHeight[i] = h;
            mDrawUniforms.textureFiltering[i] = f;
            drawChanged = true;
        }
    }
    if (drawChanged) {
        mDrawUniformOffset = pushBlock(&mDrawUniforms, sizeof(mDrawUniforms));
        mPrimDepthDirty = false;
    }
}

void GfxRenderingAPIVK::DrawTriangles(float buf_vbo[], size_t buf_vbo_len, size_t buf_vbo_num_tris) {
    if (mShaderProgram == nullptr || !mFrameActive) {
        return;
    }
    if (mCurrentFramebuffer < 0 || mCurrentFramebuffer >= (int)mFramebuffers.size()) {
        return;
    }
    EnsurePassActive(mCurrentFramebuffer);
    FramebufferVK& fb = mFramebuffers[mCurrentFramebuffer];
    if (!fb.mPassActive || fb.mCommandBuffer == VK_NULL_HANDLE) {
        return;
    }
    FrameSlot& slot = mFrames[mFrameSlot];
    VkCommandBuffer cmd = fb.mCommandBuffer;

    // Pipeline (covers shader + depth + cull + blend + msaa state)
    VkPipeline pipeline = GetPipelineForState(mShaderProgram, fb);
    if (pipeline == VK_NULL_HANDLE) {
        return;
    }
    if (pipeline != fb.mLastPipeline) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        fb.mLastPipeline = pipeline;
        fb.mLastShaderProgram = mShaderProgram;
    }

    // Decal depth bias (dynamic state, mirrors the Metal SSDB computation)
    float bias = 0.0f;
    if (mCurrentZmodeDecal) {
        const int n64modeFactor = 120;
        const int noVanishFactor = 100;
        switch (Ship::Context::GetRawInstance()->GetConsoleVariables()->GetInteger(CVAR_Z_FIGHTING_MODE, 0)) {
            case 1:
                bias = -1.0f * (float)mRenderTargetHeight / n64modeFactor;
                break;
            case 2:
                bias = -1.0f * (float)mRenderTargetHeight / noVanishFactor;
                break;
            default:
                bias = -2.0f;
        }
        vkCmdSetDepthBias(cmd, 0.0f, 0.0f, bias);
    } else if (fb.mLastDepthBias != 0.0f) {
        vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 0.0f);
    }
    fb.mLastDepthBias = bias;

    // Uniforms (ring + dynamic offsets on set 0)
    WriteDrawUniformsIfDirty();
    uint32_t offsets[2] = { mFrameUniformOffset, mDrawUniformOffset };
    if (memcmp(offsets, fb.mLastSet0Offsets, sizeof(offsets)) != 0) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mPipelineLayout, 0, 1, &slot.set0, 2, offsets);
        memcpy(fb.mLastSet0Offsets, offsets, sizeof(offsets));
    }

    // Texture descriptor set (set 1): rebuilt when any binding changes
    VkImageView views[SHADER_MAX_TEXTURES];
    VkSampler samplers[SHADER_MAX_TEXTURES];
    bool texChanged = false;
    for (int i = 0; i < SHADER_MAX_TEXTURES; i++) {
        static const TextureDataVK kEmptyTex;
        const TextureDataVK& tex = mCurrentTextureIds[i] < mTextures.size() ? mTextures[mCurrentTextureIds[i]] : kEmptyTex;
        bool used = mShaderProgram->usedTextures[i];
        views[i] = used && tex.view != VK_NULL_HANDLE ? tex.view : mDummyTexture.view;
        samplers[i] = used && tex.sampler != VK_NULL_HANDLE ? tex.sampler : mDummyTexture.sampler;
        if (used && mCurrentTextureIds[i] < mTextures.size()) {
            mTextures[mCurrentTextureIds[i]].lastBoundFrame = mFrameCounter;
        }
        if (views[i] != fb.mLastBoundViews[i] || samplers[i] != fb.mLastBoundSamplers[i]) {
            texChanged = true;
        }
    }
    if (texChanged) {
        VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        dsa.descriptorPool = slot.descriptorPool;
        dsa.descriptorSetCount = 1;
        dsa.pSetLayouts = &mSet1Layout;
        VkDescriptorSet set1 = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(mDevice, &dsa, &set1) != VK_SUCCESS) {
            static uint64_t sLastLog = 0;
            if (SDL_GetTicks64() - sLastLog > 1000) {
                sLastLog = SDL_GetTicks64();
                SPDLOG_ERROR("Vulkan: descriptor set allocation failed (pool exhausted?)");
            }
        } else {
            VkDescriptorImageInfo imageInfos[SHADER_MAX_TEXTURES];
            VkWriteDescriptorSet writes[SHADER_MAX_TEXTURES] = {};
            for (uint32_t i = 0; i < SHADER_MAX_TEXTURES; i++) {
                imageInfos[i] = { samplers[i], views[i], VK_IMAGE_LAYOUT_GENERAL };
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = set1;
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                writes[i].pImageInfo = &imageInfos[i];
            }
            vkUpdateDescriptorSets(mDevice, SHADER_MAX_TEXTURES, writes, 0, nullptr);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mPipelineLayout, 1, 1, &set1, 0, nullptr);
            memcpy(fb.mLastBoundViews, views, sizeof(views));
            memcpy(fb.mLastBoundSamplers, samplers, sizeof(samplers));
        }
    }

    // Vertex data
    size_t dataSize = sizeof(float) * buf_vbo_len;
    if (mVertexRingOffset + dataSize > slot.vertexCapacity && !GrowVertexRing(slot, dataSize)) {
        // still full (at the 256 MB cap, or out of memory): skip this draw, nothing else
        static uint64_t sLastLog = 0;
        if (SDL_GetTicks64() - sLastLog > 1000) {
            sLastLog = SDL_GetTicks64();
            SPDLOG_ERROR("Vulkan: vertex ring overflow, dropping draw");
        }
        return;
    }
    memcpy(slot.vertexMapped + mVertexRingOffset, buf_vbo, dataSize);
    VkDeviceSize vbOffset = mVertexRingOffset;
    vkCmdBindVertexBuffers(cmd, 0, 1, &slot.vertexBuffer, &vbOffset);
    mVertexRingOffset += dataSize;
    mFrameVertexBytes += dataSize;
    mVertexRingPeak = std::max(mVertexRingPeak, mFrameVertexBytes);

    vkCmdDraw(cmd, (uint32_t)(buf_vbo_num_tris * 3), 1, 0, 0);
}

void GfxRenderingAPIVK::OnResize() {
    mSwapchainNeedsRecreate = true;
}

void GfxRenderingAPIVK::StartFrame() {
    mFrameUniforms.frameCount++;
    if (mFrameUniforms.frameCount > 150) {
        mFrameUniforms.frameCount = 0;
    }
    mFrameUniformsDirty = true;
}

void GfxRenderingAPIVK::EnsurePassActive(int fbId) {
    if (fbId < 0 || fbId >= (int)mFramebuffers.size()) {
        return;
    }
    if (fbId == 0 && (!mImageAcquired || mSwapchainImageIndex >= mSwapchainImages.size() ||
                      mSwapchainImageIndex >= mSwapchainImageUsed.size())) {
        return; // no acquired swapchain image to draw into this frame
    }
    FramebufferVK& fb = mFramebuffers[fbId];
    if (fb.mPassActive) {
        return;
    }

    if (fb.mCommandBuffer == VK_NULL_HANDLE) {
        VkCommandBufferAllocateInfo ai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        ai.commandPool = mFrames[mFrameSlot].commandPool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(mDevice, &ai, &fb.mCommandBuffer));
        mFrames[mFrameSlot].commandBuffers.push_back(fb.mCommandBuffer);
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(fb.mCommandBuffer, &bi));

        if (fbId == 0 && !mSwapchainImageUsed[mSwapchainImageIndex]) {
            // First use of this swapchain image: bring it into GENERAL
            TransitionToGeneral(fb.mCommandBuffer, mSwapchainImages[mSwapchainImageIndex], VK_IMAGE_ASPECT_COLOR_BIT,
                                1);
            mSwapchainImageUsed[mSwapchainImageIndex] = true;
        } else if (fbId == 0) {
            // Coming back from PRESENT_SRC
            VkImageMemoryBarrier barrier = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
            barrier.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = mSwapchainImages[mSwapchainImageIndex];
            barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            barrier.srcAccessMask = 0;
            barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            vkCmdPipelineBarrier(fb.mCommandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        }
    }

    if (fb.mFramebuffer == VK_NULL_HANDLE || fb.mRenderPass == VK_NULL_HANDLE) {
        return; // not a render target
    }

    VkRenderPassBeginInfo rpbi = { VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
    rpbi.renderPass = fb.mRenderPass;
    rpbi.framebuffer = fb.mFramebuffer;
    rpbi.renderArea = { { 0, 0 }, { fb.mWidth, fb.mHeight } };
    vkCmdBeginRenderPass(fb.mCommandBuffer, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    fb.mPassActive = true;

    // Dynamic state must be set before the first draw of the pass
    if (fb.mViewport.width == 0.0f && fb.mViewport.height == 0.0f) {
        fb.mViewport = { 0.0f, (float)fb.mHeight, (float)fb.mWidth, -(float)fb.mHeight, 0.0f, 1.0f };
    }
    if (fb.mScissor.extent.width == 0 && fb.mScissor.extent.height == 0) {
        fb.mScissor = { { 0, 0 }, { fb.mWidth, fb.mHeight } };
    }
    vkCmdSetViewport(fb.mCommandBuffer, 0, 1, &fb.mViewport);
    vkCmdSetScissor(fb.mCommandBuffer, 0, 1, &fb.mScissor);
    vkCmdSetDepthBias(fb.mCommandBuffer, 0.0f, 0.0f, fb.mLastDepthBias);

    // Pipeline/descriptor state does not survive across render passes
    fb.mLastPipeline = VK_NULL_HANDLE;
    fb.mLastShaderProgram = nullptr;
    for (uint32_t i = 0; i < 2; i++) {
        fb.mLastSet0Offsets[i] = UINT32_MAX;
    }
    for (int i = 0; i < SHADER_MAX_TEXTURES; i++) {
        fb.mLastBoundViews[i] = nullptr;
        fb.mLastBoundSamplers[i] = nullptr;
    }
}

void GfxRenderingAPIVK::EndPass(FramebufferVK& fb) {
    if (fb.mPassActive) {
        vkCmdEndRenderPass(fb.mCommandBuffer);
        fb.mPassActive = false;
    }
}

void GfxRenderingAPIVK::RestartPass(FramebufferVK& fb) {
    int fbId = (int)(&fb - mFramebuffers.data());
    EnsurePassActive(fbId);
}

void GfxRenderingAPIVK::StartDrawToFramebuffer(int fbId, float noiseScale) {
    if (fbId < 0 || fbId >= (int)mFramebuffers.size()) {
        return;
    }
    FramebufferVK& fb = mFramebuffers[fbId];
    mRenderTargetHeight = (int32_t)mTextures[fb.mTextureId].height;
    mCurrentFramebuffer = fbId;
    if (std::find(mDrawnFramebuffers.begin(), mDrawnFramebuffers.end(), fbId) == mDrawnFramebuffers.end()) {
        mDrawnFramebuffers.push_back(fbId);
    }

    if (noiseScale != 0.0f) {
        float inv = 1.0f / noiseScale;
        if (mFrameUniforms.noiseScale != inv) {
            mFrameUniforms.noiseScale = inv;
            mFrameUniformsDirty = true;
        }
    }

    if (mFrameActive && fb.mRenderTarget) {
        EnsurePassActive(fbId);
    }
}

void GfxRenderingAPIVK::ClearFramebuffer(bool color, bool depth) {
    if ((!color && !depth) || mCurrentFramebuffer >= (int)mFramebuffers.size()) {
        return;
    }
    FramebufferVK& fb = mFramebuffers[mCurrentFramebuffer];
    if (!fb.mPassActive) {
        return;
    }

    VkClearAttachment clears[2];
    uint32_t count = 0;
    if (color) {
        clears[count].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        clears[count].colorAttachment = 0;
        clears[count].clearValue.color = { { 0.0f, 0.0f, 0.0f, 1.0f } };
        count++;
    }
    if (depth && fb.mHasDepthBuffer) {
        clears[count].aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        clears[count].colorAttachment = 0;
        clears[count].clearValue.depthStencil = { 1.0f, 0 };
        count++;
    }
    if (count == 0) {
        return;
    }
    VkClearRect rect = { { { 0, 0 }, { fb.mWidth, fb.mHeight } }, 0, 1 };
    vkCmdClearAttachments(fb.mCommandBuffer, count, clears, 1, &rect);
}

void GfxRenderingAPIVK::ClearDepthRegion(int x, int y, int w, int h) {
    if (mCurrentFramebuffer >= (int)mFramebuffers.size()) return;
    FramebufferVK& fb = mFramebuffers[mCurrentFramebuffer];
    if (!fb.mPassActive || !fb.mHasDepthBuffer) {
        return;
    }
    int32_t sy = std::max(0, (int)mRenderTargetHeight - y - h);
    VkClearAttachment clear = {};
    clear.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    clear.clearValue.depthStencil = { 1.0f, 0 };
    VkClearRect rect = { { { std::max(0, x), sy },
                           { (uint32_t)std::max(0, std::min(w, (int)fb.mWidth - x)),
                             (uint32_t)std::max(0, std::min(h, (int)fb.mHeight - sy)) } },
                         0, 1 };
    if (rect.rect.extent.width == 0 || rect.rect.extent.height == 0) {
        return;
    }
    vkCmdClearAttachments(fb.mCommandBuffer, 1, &clear, 1, &rect);
}

int GfxRenderingAPIVK::CreateFramebuffer() {
    if (!mDeviceReady) {
        size_t index = mFramebuffers.size();
        mFramebuffers.resize(index + 1);
        return (int)index;
    }
    uint32_t textureId = NewTexture();
    mTextures[textureId].sampler = GetSampler(true, G_TX_WRAP, G_TX_WRAP);

    size_t index = mFramebuffers.size();
    mFramebuffers.resize(mFramebuffers.size() + 1);
    FramebufferVK& fb = mFramebuffers.back();
    fb.mTextureId = textureId;
    fb.mMsaaLevel = 1;
    return (int)index;
}

void GfxRenderingAPIVK::UpdateFramebufferParameters(int fbId, uint32_t width, uint32_t height, uint32_t msaaLevel,
                                                    bool opengl_invertY, bool render_target, bool has_depth_buffer,
                                                    bool can_extract_depth) {
    if (fbId == 0) {
        // The swapchain tracks the drawable size in NewFrame
        return;
    }
    if (fbId < 0 || fbId >= (int)mFramebuffers.size() || !mDeviceReady) {
        return;
    }

    FramebufferVK& fb = mFramebuffers[fbId];
    TextureDataVK& tex = mTextures[fb.mTextureId];

    width = std::max(width, 1u);
    height = std::max(height, 1u);
    msaaLevel = std::max(msaaLevel, 1u);
    // Sample counts must be a power of two supported for both color and depth.
    while (msaaLevel > 1 &&
           ((msaaLevel & (msaaLevel - 1)) != 0 ||
            (mDeviceProps.limits.framebufferColorSampleCounts & msaaLevel) == 0 ||
            (has_depth_buffer && (mDeviceProps.limits.framebufferDepthSampleCounts & msaaLevel) == 0))) {
        msaaLevel--;
    }

    bool diff = fb.mWidth != width || fb.mHeight != height || fb.mMsaaLevel != msaaLevel ||
                fb.mHasDepthBuffer != has_depth_buffer || fb.mRenderTarget != render_target;
    if (!diff) {
        return;
    }

    // Recorded-but-unsubmitted command buffers may still reference the old
    // attachments/views; vkDeviceWaitIdle only covers submitted work. Defer
    // every destroy to the current slot's garbage (freed after its fence)
    // and reset this framebuffer's recording state.
    if (fb.mPassActive) {
        EndPass(fb);
    }
    fb.mPassActive = false;
    fb.mHasEnded = false;
    fb.mLastPipeline = VK_NULL_HANDLE;
    fb.mLastShaderProgram = nullptr;
    for (uint32_t i = 0; i < 2; i++) {
        fb.mLastSet0Offsets[i] = UINT32_MAX;
    }
    for (int i = 0; i < SHADER_MAX_TEXTURES; i++) {
        fb.mLastBoundViews[i] = nullptr;
        fb.mLastBoundSamplers[i] = nullptr;
    }

    // Color texture (sampled + render target + blit source/destination)
    DestroyTextureData(tex, true);
    CreateImage(width, height, 1, VK_SAMPLE_COUNT_1_BIT, mSwapchainFormat,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                tex.image, tex.memory);
    tex.view = CreateImageView(tex.image, mSwapchainFormat, VK_IMAGE_ASPECT_COLOR_BIT, 1);
    tex.width = width;
    tex.height = height;

    VkCommandBuffer cmd = BeginOneShot();
    TransitionToGeneral(cmd, tex.image, VK_IMAGE_ASPECT_COLOR_BIT, 1);

    auto destroyTarget = [&](VkImage& img, VkDeviceMemory& mem, VkImageView& view) {
        if (view != VK_NULL_HANDLE) {
            FrameSlot& slot = mFrames[mFrameSlot];
            slot.garbageViews.push_back(view);
            slot.garbageImages.push_back({ img, mem });
            view = VK_NULL_HANDLE;
            img = VK_NULL_HANDLE;
            mem = VK_NULL_HANDLE;
        }
    };
    destroyTarget(fb.mDepthImage, fb.mDepthMemory, fb.mDepthView);
    destroyTarget(fb.mMsaaImage, fb.mMsaaMemory, fb.mMsaaView);
    destroyTarget(fb.mMsaaDepthImage, fb.mMsaaDepthMemory, fb.mMsaaDepthView);

    if (has_depth_buffer) {
        CreateImage(width, height, 1, VK_SAMPLE_COUNT_1_BIT, mDepthFormat,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, fb.mDepthImage,
                    fb.mDepthMemory);
        fb.mDepthView = CreateImageView(fb.mDepthImage, mDepthFormat, VK_IMAGE_ASPECT_DEPTH_BIT, 1);
        TransitionToGeneral(cmd, fb.mDepthImage, VK_IMAGE_ASPECT_DEPTH_BIT, 1);
    }

    if (msaaLevel > 1) {
        CreateImage(width, height, 1, (VkSampleCountFlagBits)msaaLevel, mSwapchainFormat,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT, fb.mMsaaImage,
                    fb.mMsaaMemory);
        fb.mMsaaView = CreateImageView(fb.mMsaaImage, mSwapchainFormat, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        TransitionToGeneral(cmd, fb.mMsaaImage, VK_IMAGE_ASPECT_COLOR_BIT, 1);
        if (has_depth_buffer) {
            CreateImage(width, height, 1, (VkSampleCountFlagBits)msaaLevel, mDepthFormat,
                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, fb.mMsaaDepthImage, fb.mMsaaDepthMemory);
            fb.mMsaaDepthView = CreateImageView(fb.mMsaaDepthImage, mDepthFormat, VK_IMAGE_ASPECT_DEPTH_BIT, 1);
            TransitionToGeneral(cmd, fb.mMsaaDepthImage, VK_IMAGE_ASPECT_DEPTH_BIT, 1);
        }
    }
    EndOneShot(cmd);

    fb.mWidth = width;
    fb.mHeight = height;
    fb.mMsaaLevel = msaaLevel;
    fb.mHasDepthBuffer = has_depth_buffer;
    fb.mRenderTarget = render_target;

    if (fb.mFramebuffer != VK_NULL_HANDLE) {
        mFrames[mFrameSlot].garbageFramebuffers.push_back(fb.mFramebuffer);
        fb.mFramebuffer = VK_NULL_HANDLE;
    }

    if (render_target) {
        fb.mRenderPass = GetRenderPass(msaaLevel, has_depth_buffer);
        std::vector<VkImageView> attachments;
        if (msaaLevel > 1) {
            attachments.push_back(fb.mMsaaView);
            attachments.push_back(tex.view);
            if (has_depth_buffer) {
                attachments.push_back(fb.mMsaaDepthView);
            }
        } else {
            attachments.push_back(tex.view);
            if (has_depth_buffer) {
                attachments.push_back(fb.mDepthView);
            }
        }
        VkFramebufferCreateInfo fci = { VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        fci.renderPass = fb.mRenderPass;
        fci.attachmentCount = (uint32_t)attachments.size();
        fci.pAttachments = attachments.data();
        fci.width = width;
        fci.height = height;
        fci.layers = 1;
        VK_CHECK(vkCreateFramebuffer(mDevice, &fci, nullptr, &fb.mFramebuffer));
    } else {
        fb.mRenderPass = VK_NULL_HANDLE;
    }
}

void GfxRenderingAPIVK::CopyFramebuffer(int fbDstId, int fbSrcId, int srcX0, int srcY0, int srcX1, int srcY1,
                                        int dstX0, int dstY0, int dstX1, int dstY1) {
    if (fbSrcId < 0 || fbDstId < 0 || fbSrcId >= (int)mFramebuffers.size() || fbDstId >= (int)mFramebuffers.size() || !mFrameActive) {
        return;
    }
    FramebufferVK& src = mFramebuffers[fbSrcId];
    TextureDataVK& srcTex = mTextures[src.mTextureId];
    TextureDataVK& dstTex = mTextures[mFramebuffers[fbDstId].mTextureId];
    if (srcTex.image == VK_NULL_HANDLE || dstTex.image == VK_NULL_HANDLE || src.mCommandBuffer == VK_NULL_HANDLE) {
        return;
    }

    bool wasActive = src.mPassActive;
    EndPass(src);
    FullBarrier(src.mCommandBuffer);

    VkImageBlit blit = {};
    blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    blit.srcOffsets[0] = { srcX0, srcY0, 0 };
    blit.srcOffsets[1] = { srcX1, srcY1, 1 };
    blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    blit.dstOffsets[0] = { dstX0, dstY0, 0 };
    blit.dstOffsets[1] = { dstX1, dstY1, 1 };
    vkCmdBlitImage(src.mCommandBuffer, srcTex.image, VK_IMAGE_LAYOUT_GENERAL, dstTex.image, VK_IMAGE_LAYOUT_GENERAL,
                   1, &blit, VK_FILTER_NEAREST);
    FullBarrier(src.mCommandBuffer);

    if (wasActive) {
        RestartPass(src);
    }
}

void GfxRenderingAPIVK::ResolveMSAAColorBuffer(int fbIdTarget, int fbIdSrc) {
    if (fbIdSrc < 0 || fbIdTarget < 0 || fbIdSrc >= (int)mFramebuffers.size() || fbIdTarget >= (int)mFramebuffers.size() || !mFrameActive) {
        return;
    }
    FramebufferVK& src = mFramebuffers[fbIdSrc];
    TextureDataVK& srcTex = mTextures[src.mTextureId];
    TextureDataVK& dstTex = mTextures[mFramebuffers[fbIdTarget].mTextureId];

    if (srcTex.width != dstTex.width || srcTex.height != dstTex.height) {
        return;
    }

    // Ending the src render pass executes its MSAA resolve into the sampled
    // texture; then copy that into the target.
    if (fbIdTarget != 0) {
        if (src.mCommandBuffer == VK_NULL_HANDLE) {
            return;
        }
        EndPass(src);
        src.mHasEnded = true; // mirrors Metal: src no longer recorded into
        FullBarrier(src.mCommandBuffer);
        VkImageCopy copy = {};
        copy.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        copy.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        copy.extent = { srcTex.width, srcTex.height, 1 };
        vkCmdCopyImage(src.mCommandBuffer, srcTex.image, VK_IMAGE_LAYOUT_GENERAL, dstTex.image,
                       VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        FullBarrier(src.mCommandBuffer);
    } else {
        FramebufferVK& dst = mFramebuffers[0];
        EnsurePassActive(0);
        EndPass(dst);
        FullBarrier(dst.mCommandBuffer);
        VkImageCopy copy = {};
        copy.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        copy.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        copy.extent = { srcTex.width, srcTex.height, 1 };
        vkCmdCopyImage(dst.mCommandBuffer, srcTex.image, VK_IMAGE_LAYOUT_GENERAL, dstTex.image,
                       VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        FullBarrier(dst.mCommandBuffer);
        RestartPass(dst);
    }
}

// Submits the framebuffer's command buffer (preceded by pending uploads) and
// waits for completion. Used by the synchronous readback paths.
void GfxRenderingAPIVK::SubmitFramebufferAndWait(int fbId) {
    FramebufferVK& fb = mFramebuffers[fbId];
    EndPass(fb);
    VK_CHECK(vkEndCommandBuffer(fb.mCommandBuffer));

    std::vector<VkCommandBuffer> cmds;
    if (mUploadCmd != VK_NULL_HANDLE) {
        VK_CHECK(vkEndCommandBuffer(mUploadCmd));
        cmds.push_back(mUploadCmd);
        mUploadCmd = VK_NULL_HANDLE;
        mStagingOffset = 0;
    }
    cmds.push_back(fb.mCommandBuffer);

    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = (uint32_t)cmds.size();
    si.pCommandBuffers = cmds.data();
    VK_CHECK(vkQueueSubmit(mQueue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(mQueue));

    fb.mCommandBuffer = VK_NULL_HANDLE;
    fb.mPassActive = false;
    fb.mHasEnded = false;
    auto it = std::find(mDrawnFramebuffers.begin(), mDrawnFramebuffers.end(), fbId);
    if (it != mDrawnFramebuffers.end()) {
        mDrawnFramebuffers.erase(it);
    }
}

void GfxRenderingAPIVK::ReadFramebufferToCPU(int fbId, uint32_t width, uint32_t height, uint16_t* rgba16Buf) {
    if (fbId < 0 || fbId >= (int)mFramebuffers.size() || !mFrameActive) {
        return;
    }
    FramebufferVK& fb = mFramebuffers[fbId];
    TextureDataVK& tex = mTextures[fb.mTextureId];
    const bool bgr = mSwapchainFormat == VK_FORMAT_B8G8R8A8_UNORM;

    auto convert = [&](const uint8_t* px, uint32_t count) {
        for (uint32_t i = 0; i < count; i++) {
            uint8_t c0 = px[i * 4 + 0];
            uint8_t g = px[i * 4 + 1];
            uint8_t c2 = px[i * 4 + 2];
            uint8_t a = px[i * 4 + 3];
            uint8_t r = bgr ? c2 : c0;
            uint8_t b = bgr ? c0 : c2;
            rgba16Buf[i] = ((r >> 3) << 11) | ((g >> 3) << 6) | ((b >> 3) << 1) | (a >> 7);
        }
    };

    size_t needed = (size_t)width * height * 4;
    if (mScreenReadbackCapacity < needed) {
        if (mScreenReadbackBuffer != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(mDevice);
            vkDestroyBuffer(mDevice, mScreenReadbackBuffer, nullptr);
            vkFreeMemory(mDevice, mScreenReadbackMemory, nullptr);
        }
        CreateBuffer(needed, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     mScreenReadbackBuffer, mScreenReadbackMemory, &mScreenReadbackMapped);
        mScreenReadbackCapacity = needed;
    }

    if (fbId == 0) {
        // Deferred path (mirrors Metal): serve last frame's pixels, request a
        // copy at the end of this frame.
        if (mScreenReadbackDataReady) {
            convert(mScreenReadbackMapped, mScreenReadbackWidth * mScreenReadbackHeight);
            mScreenReadbackDataReady = false;
        }
        mScreenReadbackRequested = true;
        mScreenReadbackWidth = width;
        mScreenReadbackHeight = height;
        return;
    }

    // Offscreen framebuffer (e.g. Paper Mario's shading palette): synchronous
    if (fb.mCommandBuffer == VK_NULL_HANDLE || tex.image == VK_NULL_HANDLE) {
        memset(rgba16Buf, 0, sizeof(uint16_t) * width * height);
        return;
    }

    EndPass(fb);
    FullBarrier(fb.mCommandBuffer);
    VkBufferImageCopy copy = {};
    copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    copy.imageExtent = { std::min(width, tex.width), std::min(height, tex.height), 1 };
    vkCmdCopyImageToBuffer(fb.mCommandBuffer, tex.image, VK_IMAGE_LAYOUT_GENERAL, mScreenReadbackBuffer, 1, &copy);
    FullBarrier(fb.mCommandBuffer);
    SubmitFramebufferAndWait(fbId);

    convert(mScreenReadbackMapped, width * height);
}

std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff>
GfxRenderingAPIVK::GetPixelDepth(int fbId, const std::set<std::pair<float, float>>& coordinates) {
    std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff> res;
    // Callers (Interpreter::GetPixelDepth) look up every requested coordinate in the
    // result, so never return a partial map: answer 0 (nearest) when no depth
    // readback is possible, e.g. outside a frame (game logic runs before StartFrame).
    // fb 0 must never be early-submitted: its command buffer waits on the
    // acquire semaphore, which only EndFrame's submit consumes.
    if (fbId <= 0 || fbId >= (int)mFramebuffers.size() || !mFrameActive ||
        mFramebuffers[fbId].mDepthImage == VK_NULL_HANDLE || mFramebuffers[fbId].mCommandBuffer == VK_NULL_HANDLE) {
        for (const auto& coord : coordinates) {
            res.emplace(coord, 0);
        }
        return res;
    }
    FramebufferVK& fb = mFramebuffers[fbId];

    size_t needed = coordinates.size() * sizeof(float);
    if (mScreenReadbackCapacity < needed) {
        if (mScreenReadbackBuffer != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(mDevice);
            vkDestroyBuffer(mDevice, mScreenReadbackBuffer, nullptr);
            vkFreeMemory(mDevice, mScreenReadbackMemory, nullptr);
        }
        CreateBuffer(needed, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     mScreenReadbackBuffer, mScreenReadbackMemory, &mScreenReadbackMapped);
        mScreenReadbackCapacity = needed;
    }

    bool wasActive = fb.mPassActive;
    EndPass(fb);
    FullBarrier(fb.mCommandBuffer);

    std::vector<VkBufferImageCopy> regions;
    regions.reserve(coordinates.size());
    size_t i = 0;
    for (const auto& coord : coordinates) {
        VkBufferImageCopy copy = {};
        copy.bufferOffset = i * sizeof(float);
        copy.imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 };
        int32_t cx = std::clamp((int32_t)coord.first, 0, (int32_t)fb.mWidth - 1);
        int32_t cy = std::clamp((int32_t)(fb.mHeight - 1 - coord.second), 0, (int32_t)fb.mHeight - 1);
        copy.imageOffset = { cx, cy, 0 };
        copy.imageExtent = { 1, 1, 1 };
        regions.push_back(copy);
        i++;
    }
    vkCmdCopyImageToBuffer(fb.mCommandBuffer, fb.mDepthImage, VK_IMAGE_LAYOUT_GENERAL, mScreenReadbackBuffer,
                           (uint32_t)regions.size(), regions.data());
    FullBarrier(fb.mCommandBuffer);
    SubmitFramebufferAndWait(fbId);

    const float* depthValues = (const float*)mScreenReadbackMapped;
    i = 0;
    for (const auto& coord : coordinates) {
        res.emplace(coord, (uint16_t)(depthValues[i++] * 65532.0f));
    }

    if (wasActive) {
        // Caller may keep drawing to this framebuffer afterwards
        StartDrawToFramebuffer(fbId, 0.0f);
    }
    return res;
}

void GfxRenderingAPIVK::EndFrame() {
    if (!mFrameActive || !mImageAcquired) {
        // Backgrounded or acquire failed: nothing was presented. Recorded
        // command buffers are recycled by the next NewFrame pool reset.
        for (auto& fb : mFramebuffers) {
            fb.mCommandBuffer = VK_NULL_HANDLE;
            fb.mPassActive = false;
            fb.mHasEnded = false;
        }
        mDrawnFramebuffers.clear();
        mUploadCmd = VK_NULL_HANDLE;
        mFrameActive = false;
        return;
    }
    FrameSlot& slot = mFrames[mFrameSlot];

    std::vector<VkCommandBuffer> cmds;
    if (mUploadCmd != VK_NULL_HANDLE) {
        VK_CHECK(vkEndCommandBuffer(mUploadCmd));
        cmds.push_back(mUploadCmd);
        mUploadCmd = VK_NULL_HANDLE;
    }

    std::sort(mDrawnFramebuffers.begin(), mDrawnFramebuffers.end());
    for (int fbId : mDrawnFramebuffers) {
        if (fbId == 0) {
            continue;
        }
        FramebufferVK& fb = mFramebuffers[fbId];
        if (fb.mCommandBuffer == VK_NULL_HANDLE) {
            continue;
        }
        EndPass(fb);
        VK_CHECK(vkEndCommandBuffer(fb.mCommandBuffer));
        cmds.push_back(fb.mCommandBuffer);
    }

    // Screen framebuffer last
    EnsurePassActive(0);
    FramebufferVK& screen = mFramebuffers[0];
    EndPass(screen);

    if (mScreenReadbackRequested && mScreenReadbackBuffer != VK_NULL_HANDLE) {
        FullBarrier(screen.mCommandBuffer);
        VkBufferImageCopy copy = {};
        copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        copy.imageExtent = { std::min(mScreenReadbackWidth, mSwapchainExtent.width),
                             std::min(mScreenReadbackHeight, mSwapchainExtent.height), 1 };
        vkCmdCopyImageToBuffer(screen.mCommandBuffer, mSwapchainImages[mSwapchainImageIndex],
                               VK_IMAGE_LAYOUT_GENERAL, mScreenReadbackBuffer, 1, &copy);
        mScreenReadbackRequested = false;
        mScreenReadbackDataReady = true;
    }


    // GENERAL -> PRESENT_SRC for the swapchain image
    {
        VkImageMemoryBarrier barrier = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
        barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = mSwapchainImages[mSwapchainImageIndex];
        barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask = 0;
        vkCmdPipelineBarrier(screen.mCommandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    }
    VK_CHECK(vkEndCommandBuffer(screen.mCommandBuffer));
    cmds.push_back(screen.mCommandBuffer);

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &slot.imageAvailable;
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = (uint32_t)cmds.size();
    si.pCommandBuffers = cmds.data();
    VkSemaphore renderFinished = mSwapchainImageIndex < mRenderFinishedSemaphores.size()
                                     ? mRenderFinishedSemaphores[mSwapchainImageIndex]
                                     : slot.renderFinished;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &renderFinished;
    const VkResult submit = vkQueueSubmit(mQueue, 1, &si, slot.fence);
    if (submit != VK_SUCCESS) {
        // Do not mark the fence in flight: it will never signal, and the
        // next NewFrame would wait on it forever (silent ANR).
        SPDLOG_ERROR("Vulkan: vkQueueSubmit failed ({}); skipping present", (int)submit);
        mImageAcquired = false;
        mSwapchainNeedsRecreate = true;
        // The acquire semaphore's state is now undefined; recreate it so the
        // next acquire does not reuse a possibly-signaled semaphore.
        vkDestroySemaphore(mDevice, slot.imageAvailable, nullptr);
        VkSemaphoreCreateInfo sci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        VK_CHECK(vkCreateSemaphore(mDevice, &sci, nullptr, &slot.imageAvailable));
        for (auto& fb : mFramebuffers) {
            fb.mCommandBuffer = VK_NULL_HANDLE;
            fb.mPassActive = false;
            fb.mHasEnded = false;
        }
        mDrawnFramebuffers.clear();
        mFrameActive = false;
        mFrameSlot = (mFrameSlot + 1) % VK_FRAMES_IN_FLIGHT;
        return;
    }
    slot.fenceInFlight = true;

    VkPresentInfoKHR pi = { VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &renderFinished;
    pi.swapchainCount = 1;
    pi.pSwapchains = &mSwapchain;
    pi.pImageIndices = &mSwapchainImageIndex;
    VkResult present = vkQueuePresentKHR(mQueue, &pi);
    mImageAcquired = false;
    if (present == VK_ERROR_SURFACE_LOST_KHR) {
        SPDLOG_ERROR("Vulkan: surface lost at present; tearing down for foreground restore");
        OnSurfaceLost();
    } else if (present == VK_ERROR_OUT_OF_DATE_KHR) {
        mSwapchainNeedsRecreate = true;
    } else if (present != VK_SUCCESS && present != VK_SUBOPTIMAL_KHR) {
        SPDLOG_ERROR("Vulkan: vkQueuePresentKHR failed ({})", (int)present);
        mSwapchainNeedsRecreate = true;
    }

    // Persist the pipeline cache once new pipelines have settled for 5 s.
    if (mPipelineCacheDirty && SDL_GetTicks64() - mPipelineCacheLastChange > 5000) {
        SavePipelineCache();
    }

    // Reset per-framebuffer recording state
    for (auto& fb : mFramebuffers) {
        fb.mCommandBuffer = VK_NULL_HANDLE;
        fb.mPassActive = false;
        fb.mHasEnded = false;
        fb.mLastPipeline = VK_NULL_HANDLE;
        fb.mLastShaderProgram = nullptr;
        for (uint32_t i = 0; i < 2; i++) {
            fb.mLastSet0Offsets[i] = UINT32_MAX;
        }
        for (int i = 0; i < SHADER_MAX_TEXTURES; i++) {
            fb.mLastBoundViews[i] = nullptr;
            fb.mLastBoundSamplers[i] = nullptr;
        }
        memset(&fb.mViewport, 0, sizeof(fb.mViewport));
        memset(&fb.mScissor, 0, sizeof(fb.mScissor));
        fb.mLastDepthBias = 0.0f;
    }
    mDrawnFramebuffers.clear();
    mFrameActive = false;
    mFrameSlot = (mFrameSlot + 1) % VK_FRAMES_IN_FLIGHT;
}

void GfxRenderingAPIVK::FinishRender() {
}

void* GfxRenderingAPIVK::GetFramebufferTextureId(int fbId) {
    if (fbId < 0 || fbId >= (int)mFramebuffers.size()) return nullptr;
    return GetTextureById(mFramebuffers[fbId].mTextureId);
}

void GfxRenderingAPIVK::SelectTextureFb(int fbId) {
    if (fbId < 0 || fbId >= (int)mFramebuffers.size()) return;
    SelectTexture(0, mFramebuffers[fbId].mTextureId);
}

ImTextureID GfxRenderingAPIVK::GetTextureById(int id) {
    if (id < 0 || id >= (int)mTextures.size() || !mImGuiInitialized) {
        return (ImTextureID) nullptr;
    }
    TextureDataVK& tex = mTextures[id];
    if (tex.view == VK_NULL_HANDLE) {
        return (ImTextureID) nullptr;
    }
    if (tex.imguiSet == VK_NULL_HANDLE) {
        VkSampler sampler = tex.sampler != VK_NULL_HANDLE ? tex.sampler : mDummyTexture.sampler;
        tex.imguiSet = ImGui_ImplVulkan_AddTexture(sampler, tex.view, VK_IMAGE_LAYOUT_GENERAL);
    }
    return (ImTextureID)tex.imguiSet;
}

void GfxRenderingAPIVK::SetTextureFilter(FilteringMode mode) {
    mCurrentFilterMode = mode;
    gfx_texture_cache_clear();
}

FilteringMode GfxRenderingAPIVK::GetTextureFilter() {
    return mCurrentFilterMode;
}

void GfxRenderingAPIVK::SetSrgbMode() {
    mSrgbMode = true;
}

// MARK: - Cache directory, surface lifecycle, support probe

std::string GfxRenderingAPIVK::CacheDir() {
    if (!VkCacheDirStorage().empty()) {
        return VkCacheDirStorage();
    }
    // Keyed by GPU vendor/device/driver so SPIR-V and pipeline caches are
    // never reused across GPUs or driver updates.
    char suffix[96];
    snprintf(suffix, sizeof(suffix), "cache/vulkan/%04x-%04x-%08x", mDeviceProps.vendorID, mDeviceProps.deviceID,
             mDeviceProps.driverVersion);
    std::string dir = Ship::Context::GetPathRelativeToAppDirectory(suffix);
    std::error_code ec;
    std::filesystem::create_directories(dir + "/spirv", ec);
    if (ec) {
        SPDLOG_WARN("Vulkan: could not create cache dir {}: {}", dir, ec.message());
        return "";
    }
    VkCacheDirStorage() = dir;
    return dir;
}

void GfxRenderingAPIVK::SavePipelineCache() {
    if (!mPipelineCacheDirty || mPipelineCache == VK_NULL_HANDLE || mDevice == VK_NULL_HANDLE) {
        return;
    }
    mPipelineCacheDirty = false;
    size_t size = 0;
    if (vkGetPipelineCacheData(mDevice, mPipelineCache, &size, nullptr) == VK_SUCCESS && size > 0) {
        std::vector<uint8_t> data(size);
        if (vkGetPipelineCacheData(mDevice, mPipelineCache, &size, data.data()) == VK_SUCCESS) {
            std::string dir = CacheDir();
            if (!dir.empty()) {
                VkWriteFile(dir + "/vk_pipelines.bin", data.data(), size);
                SPDLOG_INFO("Vulkan: pipeline cache saved ({} bytes)", size);
            }
        }
    }
}

void GfxRenderingAPIVK::OnSurfaceLost() {
    if (!mDeviceReady || !mSurfaceValid) {
        mSurfaceValid = false;
        return;
    }
    SPDLOG_INFO("Vulkan: surface lost (background); destroying swapchain and surface");
    vkDeviceWaitIdle(mDevice);
    SavePipelineCache();
    DestroySwapchainViews();
    if (mSwapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(mDevice, mSwapchain, nullptr);
        mSwapchain = VK_NULL_HANDLE;
    }
    mSwapchainImages.clear();
    mSwapchainImageUsed.clear();
    if (mSurface != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(mInstance, mSurface, nullptr);
        mSurface = VK_NULL_HANDLE;
    }
    mSurfaceValid = false;
    mSwapchainNeedsRecreate = true;
    mImageAcquired = false;
    mFrameActive = false;
    mSwapchainExtent = {};
    mSwapchainDrawableExtent = {};
    mSwapchainImageIndex = 0;
    if (!mFramebuffers.empty()) {
        mFramebuffers[0].mFramebuffer = VK_NULL_HANDLE;
        TextureDataVK& tex = mTextures[mFramebuffers[0].mTextureId];
        if (tex.imguiSet != VK_NULL_HANDLE && mImGuiInitialized) {
            ImGui_ImplVulkan_RemoveTexture(tex.imguiSet);
            tex.imguiSet = VK_NULL_HANDLE;
        }
        tex.view = VK_NULL_HANDLE;
        tex.image = VK_NULL_HANDLE;
    }
}

void GfxRenderingAPIVK::OnSurfaceRestored() {
    if (!mDeviceReady || (mSurfaceValid && mSurface != VK_NULL_HANDLE)) {
        return;
    }
    SPDLOG_INFO("Vulkan: surface restored (foreground); recreating surface and swapchain");
    if (!SDL_Vulkan_CreateSurface(mWindow, mInstance, &mSurface)) {
        SPDLOG_ERROR("Vulkan: SDL_Vulkan_CreateSurface after resume failed: {}", SDL_GetError());
        mSurface = VK_NULL_HANDLE;
        return;
    }
    mSurfaceValid = true;
    mSwapchainNeedsRecreate = true;
    int dw = 0, dh = 0;
    SDL_Vulkan_GetDrawableSize(mWindow, &dw, &dh);
    if (dw > 0 && dh > 0) {
        CreateSwapchain((uint32_t)dw, (uint32_t)dh);
    }
}

} // namespace Fast

void Vulkan_NotifySurfaceEvent(bool surfaceLost) {
    if (Fast::gActiveVkApi != nullptr) {
        if (surfaceLost) {
            Fast::gActiveVkApi->OnSurfaceLost();
        } else {
            Fast::gActiveVkApi->OnSurfaceRestored();
        }
    }
}

static bool Vulkan_Probe() {
    // Real probe (not just "loader exists"): instance with the SDL surface
    // extensions, a physical device with Vulkan >= 1.1 and a graphics queue.
    // Present support needs a surface/window, which does not exist yet;
    // VulkanInit re-checks with the real surface. Only called when Vulkan
    // was explicitly selected, never on a plain OpenGL ES startup.
    if (SDL_InitSubSystem(SDL_INIT_VIDEO) != 0) {
        SPDLOG_WARN("Vulkan probe: SDL video init failed: {}", SDL_GetError());
        return false;
    }
    if (SDL_Vulkan_LoadLibrary(nullptr) != 0) {
        SPDLOG_WARN("Vulkan probe: no Vulkan loader: {}", SDL_GetError());
        return false;
    }
    uint32_t extCount = 0;
    if (!SDL_Vulkan_GetInstanceExtensions(nullptr, &extCount, nullptr) || extCount == 0 || extCount > 64) {
        SPDLOG_WARN("Vulkan probe: SDL reports no usable Vulkan instance extensions ({})", extCount);
        return false;
    }
    std::vector<const char*> exts(extCount);
    if (!SDL_Vulkan_GetInstanceExtensions(nullptr, &extCount, exts.data()) || extCount == 0) {
        SPDLOG_WARN("Vulkan probe: SDL failed to list Vulkan instance extensions");
        return false;
    }
    exts.resize(extCount);
    for (const char* ext : exts) {
        if (ext == nullptr) {
            SPDLOG_WARN("Vulkan probe: SDL returned a null instance extension name");
            return false;
        }
    }

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "libultraship-probe";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = extCount;
    ici.ppEnabledExtensionNames = exts.data();
    VkInstance instance = VK_NULL_HANDLE;
    VkResult res = vkCreateInstance(&ici, nullptr, &instance);
    if (res != VK_SUCCESS) {
        SPDLOG_WARN("Vulkan probe: vkCreateInstance failed ({})", (int)res);
        return false;
    }
    bool supported = false;
    uint32_t devCount = 0;
    VkResult enumRes = vkEnumeratePhysicalDevices(instance, &devCount, nullptr);
    if (enumRes != VK_SUCCESS || devCount == 0 || devCount > 32) {
        SPDLOG_WARN("Vulkan probe: vkEnumeratePhysicalDevices failed ({}, {} devices)", (int)enumRes, devCount);
        vkDestroyInstance(instance, nullptr);
        return false;
    }
    std::vector<VkPhysicalDevice> devices(devCount);
    enumRes = vkEnumeratePhysicalDevices(instance, &devCount, devices.data());
    if (enumRes != VK_SUCCESS && enumRes != VK_INCOMPLETE) {
        SPDLOG_WARN("Vulkan probe: vkEnumeratePhysicalDevices list failed ({})", (int)enumRes);
        vkDestroyInstance(instance, nullptr);
        return false;
    }
    devices.resize(devCount);
    for (VkPhysicalDevice dev : devices) {
        if (dev == VK_NULL_HANDLE) {
            continue;
        }
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(dev, &props);
        if (props.apiVersion < VK_API_VERSION_1_1) {
            continue;
        }
        uint32_t qCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &qCount, nullptr);
        if (qCount == 0 || qCount > 64) {
            continue;
        }
        std::vector<VkQueueFamilyProperties> queues(qCount);
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &qCount, queues.data());
        queues.resize(qCount);
        for (const auto& q : queues) {
            if (q.queueFlags & VK_QUEUE_GRAPHICS_BIT) {
                SPDLOG_INFO("Vulkan probe: supported ({} API {}.{})", props.deviceName,
                            VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion));
                supported = true;
                break;
            }
        }
        if (supported) break;
    }
    vkDestroyInstance(instance, nullptr);
    if (!supported) {
        SPDLOG_WARN("Vulkan probe: no Vulkan 1.1 graphics device; OpenGL ES remains available");
    }
    return supported;
}

bool Vulkan_IsSupported() {
    static int sSupported = -1;
    if (sSupported >= 0) {
        return sSupported == 1;
    }
    sSupported = 0;
    if (!Vulkan_LoadLibrary()) {
        return false;
    }
    try {
        sSupported = Vulkan_Probe() ? 1 : 0;
    } catch (const std::exception& e) {
        SPDLOG_WARN("Vulkan probe threw ({}); OpenGL ES remains available", e.what());
        sSupported = 0;
    } catch (...) {
        SPDLOG_WARN("Vulkan probe threw an unknown exception; OpenGL ES remains available");
        sSupported = 0;
    }
    return sSupported == 1;
}

#endif

