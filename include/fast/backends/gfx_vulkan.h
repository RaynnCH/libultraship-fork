//
//  gfx_vulkan.h
//  libultraship
//
//  Vulkan rendering backend for Fast3D. Mirrors the Metal backend's deferred
//  per-framebuffer command buffer architecture: every framebuffer drawn during
//  a frame records into its own primary command buffer, and EndFrame submits
//  them in framebuffer-id order with the screen (fb 0, the swapchain image)
//  last, followed by the present.
//
//  Adapted for the Android fork (branch android-vulkan, based on
//  kenix3/libultraship da6daf1a) from the SDL2 variant of the Vulkan backend
//  in damiantw/PS5_Shipwright (ps5/patches/libultraship.patch, MIT per that
//  project's LICENSING.md), which itself derives from KiritoDv's
//  libultraship Vulkan backend (PR #1265) via griches/PS5_Ghostship.
//  The GPU vertex pipeline stack that variant assumes (matrix palette,
//  combiner/lighting/transform uniforms, mip/LOD, palette textures) is NOT
//  included: this backend implements the pin's CPU-transform contract, with
//  the vertex layout and uniforms of the OpenGL backend. Interpreter, GLES
//  backend and OpenGL shader template are untouched.
//
#pragma once
#ifdef ENABLE_VULKAN

#include "gfx_rendering_api.h"
#include "../interpreter.h"

#include <vulkan/vulkan.h>
#include <unordered_map>
#include <vector>
#include <string>
#include <map>
#include <cstddef>

struct SDL_Window;
struct ImDrawData;

namespace Fast {

constexpr uint32_t VK_FRAMES_IN_FLIGHT = 3;

// cantor pairing for the shader pool key (same scheme as Metal)
static inline size_t vk_cantor(uint64_t a, uint64_t b) {
    return (a + b) * (a + b + 1) / 2 + b;
}

struct vk_hash_pair_shader_ids {
    size_t operator()(const std::pair<uint64_t, uint64_t>& p) const {
        return vk_cantor(p.first, p.second);
    }
};

// std140 mirror of the per-frame constants (template block FrameUniforms,
// set 0 binding 0). Same values the OpenGL backend passes as the loose
// uniforms frame_count / noise_scale.
struct VulkanFrameUniforms {
    int32_t frameCount;
    float noiseScale;
    float pad[2];
};

// std140 mirror of the per-draw constants (template block DrawUniforms,
// set 0 binding 1). Same values the OpenGL backend passes as the loose
// uniforms prim_depth / texture_width[2] / texture_height[2] /
// texture_filtering[2]; only .x/.y of each ivec4 are used.
struct VulkanDrawUniforms {
    float primDepth;
    // std140: the shader's `vec3 pad0` after prim_depth is 16-byte aligned,
    // so texture_width starts at offset 32, not 16. Seven floats of padding
    // reproduce that layout exactly; pad[3] shifted every ivec4 by one slot
    // (texture_height read as filtering, filtering read out of range), which
    // made texSize.y == 0 and smeared textured geometry into vertical stripes.
    float pad[7];
    int32_t textureWidth[4];
    int32_t textureHeight[4];
    int32_t textureFiltering[4];
};

static_assert(sizeof(VulkanDrawUniforms) == 80, "DrawUniforms std140 size");
static_assert(offsetof(VulkanDrawUniforms, textureWidth) == 32, "DrawUniforms texture_width offset");
static_assert(offsetof(VulkanDrawUniforms, textureHeight) == 48, "DrawUniforms texture_height offset");
static_assert(offsetof(VulkanDrawUniforms, textureFiltering) == 64, "DrawUniforms texture_filtering offset");
static_assert(sizeof(VulkanFrameUniforms) == 16, "FrameUniforms std140 size");

struct ShaderProgramVK {
    uint64_t shader_id0;
    uint64_t shader_id1;

    uint8_t numInputs;
    uint8_t numFloats;
    bool usedTextures[SHADER_MAX_TEXTURES];
    bool markedForDeletion = false;

    VkShaderModule vs = VK_NULL_HANDLE;
    VkShaderModule fs = VK_NULL_HANDLE;

    uint32_t attribCount = 0;
    // aVtxPos, texcoords/clamps, fog, grayscale, up to 4 inputs (pin layout)
    VkVertexInputAttributeDescription attribs[13];

    // Pipelines keyed by packed render state (msaa level, depth test/write,
    // compare op, blend, render pass family), created lazily on first use.
    std::map<uint32_t, VkPipeline> pipelines;
};

struct TextureDataVK {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE; // owned by the sampler cache
    VkDescriptorSet imguiSet = VK_NULL_HANDLE;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t filtering = 0;
    bool linear_filtering = false;
    bool isSwapchainAlias = false; // fb 0: view belongs to the swapchain
    uint64_t lastBoundFrame = 0;   // frame counter when last bound in a draw
};

struct FramebufferVK {
    uint32_t mTextureId = 0;

    VkImage mDepthImage = VK_NULL_HANDLE;
    VkDeviceMemory mDepthMemory = VK_NULL_HANDLE;
    VkImageView mDepthView = VK_NULL_HANDLE;

    // MSAA attachments (resolve target is the main texture)
    VkImage mMsaaImage = VK_NULL_HANDLE;
    VkDeviceMemory mMsaaMemory = VK_NULL_HANDLE;
    VkImageView mMsaaView = VK_NULL_HANDLE;
    VkImage mMsaaDepthImage = VK_NULL_HANDLE;
    VkDeviceMemory mMsaaDepthMemory = VK_NULL_HANDLE;
    VkImageView mMsaaDepthView = VK_NULL_HANDLE;

    VkFramebuffer mFramebuffer = VK_NULL_HANDLE;
    VkRenderPass mRenderPass = VK_NULL_HANDLE; // canonical, owned by the pass cache

    uint32_t mWidth = 0;
    uint32_t mHeight = 0;
    uint32_t mMsaaLevel = 1;
    bool mHasDepthBuffer = false;
    bool mRenderTarget = false;

    // Per-frame recording state
    VkCommandBuffer mCommandBuffer = VK_NULL_HANDLE;
    bool mPassActive = false;
    bool mHasEnded = false;

    ShaderProgramVK* mLastShaderProgram = nullptr;
    VkPipeline mLastPipeline = VK_NULL_HANDLE;
    VkImageView mLastBoundViews[SHADER_MAX_TEXTURES] = {};
    VkSampler mLastBoundSamplers[SHADER_MAX_TEXTURES] = {};
    uint32_t mLastSet0Offsets[2] = { UINT32_MAX, UINT32_MAX };
    VkViewport mViewport = {};
    VkRect2D mScissor = {};
    float mLastDepthBias = 0.0f;
};

class GfxRenderingAPIVK final : public GfxRenderingAPI {
  public:
    ~GfxRenderingAPIVK() override = default;
    const char* GetName() override;
    int GetMaxTextureSize() override;
    GfxClipParameters GetClipParameters() override;
    void UnloadShader(ShaderProgram* oldPrg) override;
    void LoadShader(ShaderProgram* newPrg) override;
    ShaderProgram* CreateAndLoadNewShader(uint64_t shaderId0, uint64_t shaderId1) override;
    ShaderProgram* LookupShader(uint64_t shaderId0, uint64_t shaderId1) override;
    void ShaderGetInfo(ShaderProgram* prg, uint8_t* numInputs, bool usedTextures[2]) override;
    void ClearShaderCache() override;
    uint32_t NewTexture() override;
    void SelectTexture(int tile, uint32_t textureId) override;
    void UploadTexture(const uint8_t* rgba32Buf, uint32_t width, uint32_t height) override;
    uint32_t GetLastUploadSizeBytes() override {
        return mLastUploadSizeBytes;
    }
    void ResetLastUploadSize() override {
        mLastUploadSizeBytes = 0;
    }
    bool TracksUploadSize() const override {
        return true;
    }
    void SetSamplerParameters(int sampler, bool linear_filter, uint32_t cms, uint32_t cmt) override;
    void SetDepthTestAndMask(bool depth_test, bool z_upd) override;
    void SetCurrentPrimDepth(float depth) override;
    void SetZmodeDecal(bool decal) override;
    void SetViewport(int x, int y, int width, int height) override;
    void SetScissor(int x, int y, int width, int height) override;
    void SetUseAlpha(bool useAlpha) override;
    void DrawTriangles(float buf_vbo[], size_t buf_vbo_len, size_t buf_vbo_num_tris) override;
    void Init() override;
    void OnResize() override;
    void StartFrame() override;
    void EndFrame() override;
    void FinishRender() override;
    int CreateFramebuffer() override;
    void UpdateFramebufferParameters(int fb_id, uint32_t width, uint32_t height, uint32_t msaa_level,
                                     bool opengl_invertY, bool render_target, bool has_depth_buffer,
                                     bool can_extract_depth) override;
    void StartDrawToFramebuffer(int fbId, float noiseScale) override;
    void CopyFramebuffer(int fbDstId, int fbSrcId, int srcX0, int srcY0, int srcX1, int srcY1, int dstX0, int dstY0,
                         int dstX1, int dstY1) override;
    void ClearFramebuffer(bool color, bool depth) override;
    void ClearDepthRegion(int x, int y, int w, int h) override;
    void ReadFramebufferToCPU(int fbId, uint32_t width, uint32_t height, uint16_t* rgba16Buf) override;
    void ResolveMSAAColorBuffer(int fbIdTarger, int fbIdSrc) override;
    std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff>
    GetPixelDepth(int fb_id, const std::set<std::pair<float, float>>& coordinates) override;
    void* GetFramebufferTextureId(int fbId) override;
    void SelectTextureFb(int fbId) override;
    void DeleteTexture(uint32_t texId) override;
    void SetTextureFilter(FilteringMode mode) override;
    FilteringMode GetTextureFilter() override;
    void SetSrgbMode() override;
    ImTextureID GetTextureById(int id) override;

    // Called from Fast3dGui (mirrors the Metal backend's custom ImGui hooks).
    // VulkanInit creates instance/device/swapchain; it runs from
    // ImGuiBackendInit, i.e. inside GfxWindowBackendSDL2::Init, before
    // GfxRenderingAPI::Init. Returns false when no usable Vulkan device is
    // present; the caller logs and the process keeps running so the user can
    // switch back to OpenGL in the config (see Fast3dWindow fallback).
    bool VulkanInit(SDL_Window* window);
    void NewFrame();
    void RenderDrawData(ImDrawData* drawData);
    void ShutdownImGui();

    // Android surface lifecycle, driven by SDL app events forwarded from
    // GfxWindowBackendSDL2 (see Vulkan_NotifySurfaceEvent below). While the
    // surface is gone the backend records nothing and presents nothing; on
    // return the surface and swapchain are recreated.
    void OnSurfaceLost();
    void OnSurfaceRestored();

  private:
    struct FrameSlot {
        VkFence fence = VK_NULL_HANDLE;
        bool fenceInFlight = false;
        VkCommandPool commandPool = VK_NULL_HANDLE;
        VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
        VkSemaphore imageAvailable = VK_NULL_HANDLE;
        VkSemaphore renderFinished = VK_NULL_HANDLE;

        VkBuffer vertexBuffer = VK_NULL_HANDLE;
        VkDeviceMemory vertexMemory = VK_NULL_HANDLE;
        uint8_t* vertexMapped = nullptr;
        size_t vertexCapacity = 0;

        VkBuffer uniformBuffer = VK_NULL_HANDLE;
        VkDeviceMemory uniformMemory = VK_NULL_HANDLE;
        uint8_t* uniformMapped = nullptr;
        size_t uniformCapacity = 0;

        VkBuffer stagingBuffer = VK_NULL_HANDLE;
        VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
        uint8_t* stagingMapped = nullptr;
        size_t stagingCapacity = 0;

        VkDescriptorSet set0 = VK_NULL_HANDLE; // ring UBOs, static descriptor

        std::vector<std::pair<VkImage, VkDeviceMemory>> garbageImages;
        std::vector<VkImageView> garbageViews;
        std::vector<VkBuffer> garbageBuffers;
        std::vector<VkDeviceMemory> garbageMemory;
        std::vector<VkFramebuffer> garbageFramebuffers;
        std::vector<VkPipeline> garbagePipelines;
        std::vector<VkShaderModule> garbageShaderModules;
        std::vector<VkDescriptorSet> garbageImGuiSets;
        // command buffers allocated from commandPool this frame; freed once its fence signals
        std::vector<VkCommandBuffer> commandBuffers;
    };

    uint32_t FindMemoryType(uint32_t typeBits, VkMemoryPropertyFlags props);
    bool CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, VkBuffer& buffer,
                      VkDeviceMemory& memory, uint8_t** mapped);
    bool CreateImage(uint32_t width, uint32_t height, uint32_t mips, VkSampleCountFlagBits samples, VkFormat format,
                     VkImageUsageFlags usage, VkImage& image, VkDeviceMemory& memory);
    VkImageView CreateImageView(VkImage image, VkFormat format, VkImageAspectFlags aspect, uint32_t mips);
    void TransitionToGeneral(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect, uint32_t mips);
    void FullBarrier(VkCommandBuffer cmd);
    VkCommandBuffer BeginOneShot();
    void EndOneShot(VkCommandBuffer cmd);
    VkRenderPass GetRenderPass(uint32_t msaaLevel, bool hasDepth);
    VkSampler GetSampler(bool linear, uint32_t cms, uint32_t cmt);
    void EnsureUploadCmd();
    void FlushUploads();
    bool CreateSwapchain(uint32_t width, uint32_t height);
    void DestroySwapchainViews();
    void RebuildScreenFramebuffer();
    void EnsurePassActive(int fbId);
    void EndPass(FramebufferVK& fb);
    void RestartPass(FramebufferVK& fb);
    VkPipeline GetPipelineForState(ShaderProgramVK* prg, FramebufferVK& fb);
    void WriteDrawUniformsIfDirty();
    void SubmitFramebufferAndWait(int fbId);
    void CollectGarbage(FrameSlot& slot);
    bool TryCreateHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& buffer, VkDeviceMemory& memory,
                             uint8_t** mapped);
    bool GrowVertexRing(FrameSlot& slot, size_t needed);
    bool GrowUniformRing(FrameSlot& slot, size_t needed);
    void WriteSet0(FrameSlot& slot);
    void DestroyTextureData(TextureDataVK& tex, bool deferred);
    std::string CacheDir();
    void SavePipelineCache();

    SDL_Window* mWindow = nullptr;
    VkInstance mInstance = VK_NULL_HANDLE;
    VkSurfaceKHR mSurface = VK_NULL_HANDLE;
    VkPhysicalDevice mPhysicalDevice = VK_NULL_HANDLE;
    VkDevice mDevice = VK_NULL_HANDLE;
    uint32_t mQueueFamily = 0;
    VkQueue mQueue = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties mDeviceProps = {};
    bool mHasMirrorClampToEdge = false;
    bool mDeviceReady = false;
    bool mSurfaceValid = false;

    VkSwapchainKHR mSwapchain = VK_NULL_HANDLE;
    VkFormat mSwapchainFormat = VK_FORMAT_B8G8R8A8_UNORM;
    VkFormat mDepthFormat = VK_FORMAT_D32_SFLOAT; // chosen by format-feature query at init
    uint64_t mFrameCounter = 0;
    uint32_t mLastUploadSizeBytes = 0;
    VkExtent2D mSwapchainExtent = {};
    VkExtent2D mSwapchainDrawableExtent = {}; // drawable size it was built for
    VkSurfaceTransformFlagBitsKHR mSwapchainPreTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    std::vector<VkImage> mSwapchainImages;
    std::vector<VkImageView> mSwapchainViews;
    std::vector<VkFramebuffer> mSwapchainFramebuffers;
    std::vector<bool> mSwapchainImageUsed; // first-use layout tracking
    std::vector<VkSemaphore> mRenderFinishedSemaphores; // per swapchain image
    uint32_t mSwapchainImageIndex = 0;
    bool mSwapchainNeedsRecreate = false;
    bool mFrameActive = false;
    bool mImageAcquired = false;

    FrameSlot mFrames[VK_FRAMES_IN_FLIGHT];
    uint32_t mFrameSlot = 0;

    size_t mVertexRingOffset = 0;
    size_t mVertexRingCapacity = 0;
    size_t mUniformRingOffset = 0;
    size_t mUniformRingCapacity = 0;
    size_t mStagingOffset = 0;
    size_t mFrameVertexBytes = 0; // vertex bytes recorded in the current frame
    size_t mVertexRingPeak = 0;   // the most vertex bytes one frame has used
    size_t mUniformRingPeak = 0;  // the most uniform bytes one frame has used

    VkCommandBuffer mUploadCmd = VK_NULL_HANDLE;

    VkDescriptorSetLayout mSet0Layout = VK_NULL_HANDLE; // 2 dynamic UBOs
    VkDescriptorSetLayout mSet1Layout = VK_NULL_HANDLE; // 6 combined image samplers
    VkPipelineLayout mPipelineLayout = VK_NULL_HANDLE;
    VkPipelineCache mPipelineCache = VK_NULL_HANDLE; // persisted in <app>/cache/vulkan
    bool mPipelineCacheDirty = false;
    uint64_t mPipelineCacheLastChange = 0;

    std::map<uint32_t, VkRenderPass> mRenderPassCache; // key: msaa | (hasDepth << 8)
    std::map<uint32_t, VkSampler> mSamplerCache;       // key: linear/filter mode/cms/cmt

    std::unordered_map<std::pair<uint64_t, uint64_t>, ShaderProgramVK, vk_hash_pair_shader_ids> mShaderProgramPool;

    std::vector<TextureDataVK> mTextures;
    std::vector<FramebufferVK> mFramebuffers;
    std::vector<int> mDrawnFramebuffers;

    TextureDataVK mDummyTexture; // bound to unused sampler slots

    VulkanFrameUniforms mFrameUniforms = {};
    VulkanDrawUniforms mDrawUniforms = {};
    bool mFrameUniformsDirty = true;

    // Current dynamic offsets into the uniform ring (UINT32_MAX = unwritten)
    uint32_t mFrameUniformOffset = UINT32_MAX;
    uint32_t mDrawUniformOffset = UINT32_MAX;

    ShaderProgramVK* mShaderProgram = nullptr;

    int mCurrentTile = 0;
    uint32_t mCurrentTextureIds[SHADER_MAX_TEXTURES] = {};
    bool mUseAlpha = false;

    int32_t mRenderTargetHeight = 0;
    int mCurrentFramebuffer = 0;
    FilteringMode mCurrentFilterMode = FILTER_THREE_POINT;

    // Deferred screen readback (mirrors Metal)
    VkBuffer mScreenReadbackBuffer = VK_NULL_HANDLE;
    VkDeviceMemory mScreenReadbackMemory = VK_NULL_HANDLE;
    uint8_t* mScreenReadbackMapped = nullptr;
    size_t mScreenReadbackCapacity = 0;
    uint32_t mScreenReadbackWidth = 0;
    uint32_t mScreenReadbackHeight = 0;
    bool mScreenReadbackRequested = false;
    bool mScreenReadbackDataReady = false;

    bool mImGuiInitialized = false;
};

} // namespace Fast

// Probe used at backend registration time: true only when a Vulkan 1.1
// loader, instance, surface extension and a graphics+present device are
// actually present. When it returns false the Vulkan backend is not
// registered at all and a saved Window.Backend.Id of 4 falls back to the
// default (OpenGL) automatically.
bool Vulkan_IsSupported();

// Forwarded by GfxWindowBackendSDL2 on SDL_APP_WILLENTERBACKGROUND /
// SDL_APP_DIDENTERFOREGROUND (Android surface lifecycle). No-op when the
// Vulkan backend is not the active one.
void Vulkan_NotifySurfaceEvent(bool surfaceLost);

#endif
