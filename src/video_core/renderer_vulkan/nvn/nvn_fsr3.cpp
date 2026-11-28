// SPDX-FileCopyrightText: Copyright 2026 n2den contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// AMD FSR 3.1 on the NVN-HLE sink's command buffer (nvn_fsr3.h). The pass order, the internal
// images, the constants and the clears follow AMD's ffx_fsr3upscaler.cpp (FidelityFX SDK v1.1.4,
// MIT); the host code is a port of n2den's emulated-path Fsr3Upscaler (vk_fsr3_upscaler.cpp) from
// the scheduler to a plain command buffer with push descriptors.

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numbers>
#include <set>
#include <string>
#include <utility>

#include "common/alignment.h"
#include "common/logging.h"
#include "common/settings.h"
#include "video_core/fsr.h"
#include "video_core/host_shaders/fsr3_upscaler_accumulate_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_accumulate_sharpen_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_accumulate_sharpen_zfwd_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_accumulate_zfwd_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_luma_instability_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_luma_instability_zfwd_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_luma_pyramid_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_luma_pyramid_nowave_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_luma_pyramid_nowave_zfwd_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_luma_pyramid_zfwd_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_prepare_inputs_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_prepare_inputs_zfwd_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_prepare_reactivity_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_prepare_reactivity_zfwd_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_rcas_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_rcas_zfwd_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_shading_change_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_shading_change_pyramid_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_shading_change_pyramid_nowave_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_shading_change_pyramid_nowave_zfwd_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_shading_change_pyramid_zfwd_comp_spv.h"
#include "video_core/host_shaders/fsr3_upscaler_shading_change_zfwd_comp_spv.h"
#include "video_core/host_shaders/nvn_srgb_decode_comp_spv.h"
#include "video_core/nvn/upscaler_status.h"
#include "video_core/renderer_vulkan/nvn/nvn_fsr3.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace Vulkan::Nvn {

namespace {

using Kind = SinkFsr3::Kind;

// cbFSR3Upscaler in ffx_fsr3upscaler_callbacks_glsl.h (std140; the SDK's Fsr3UpscalerConstants).
struct Constants {
    std::array<s32, 2> render_size;
    std::array<s32, 2> previous_render_size;
    std::array<s32, 2> upscale_size;
    std::array<s32, 2> previous_upscale_size;
    std::array<s32, 2> max_render_size;
    std::array<s32, 2> max_upscale_size;
    std::array<f32, 4> device_to_view_depth;
    std::array<f32, 2> jitter;
    std::array<f32, 2> previous_jitter;
    std::array<f32, 2> motion_vector_scale;
    std::array<f32, 2> downscale_factor;
    std::array<f32, 2> motion_vector_jitter_cancellation;
    f32 tan_half_fov;
    f32 jitter_phase_count;
    f32 delta_time;
    f32 delta_pre_exposure;
    f32 view_space_to_meters;
    f32 frame_index;
    f32 velocity_factor;
    f32 reactiveness_scale;
    f32 shading_change_scale;
    f32 accumulation_added_per_frame;
    f32 min_disocclusion_accumulation;
};
static_assert(sizeof(Constants) == 148);

// cbSPD and cbRCAS.
struct SpdConstants {
    u32 mips;
    u32 num_work_groups;
    std::array<u32, 2> work_group_offset;
    std::array<u32, 2> render_size;
};

struct RcasConstants {
    std::array<u32, 4> config;
};

// Descriptor kinds in binding order, as the pass files number them (FSR3UPSCALER_BIND_*). Every
// pass also has the two samplers at bindings 1000 (point clamp) and 1001 (linear clamp).
constexpr Kind T = Kind::Texture;
constexpr Kind I = Kind::Image;
constexpr Kind U = Kind::Uniform;

constexpr std::array PREPARE_INPUTS{T, T, T, I, I, I, I, I, U};
constexpr std::array LUMA_PYRAMID{T, T, I, I, I, I, I, I, I, I, I, U, U};
constexpr std::array SHADING_CHANGE_PYRAMID{T, T, T, T, I, I, I, I, I, I, I, U, U};
constexpr std::array SHADING_CHANGE{T, I, U};
constexpr std::array PREPARE_REACTIVITY{T, T, T, T, T, T, T, T, T, I, I, I, U};
constexpr std::array LUMA_INSTABILITY{T, T, T, T, T, T, T, I, I, U};
constexpr std::array ACCUMULATE{T, T, T, T, T, T, T, T, T, I, I, I, U};
constexpr std::array RCAS{T, T, I, U, U};

enum PassId : size_t {
    PassPrepareInputs,
    PassLumaPyramid,
    PassShadingChangePyramid,
    PassShadingChange,
    PassPrepareReactivity,
    PassLumaInstability,
    PassAccumulate,
    PassAccumulateSharpen,
    PassRcas,
    PassCount,
};

constexpr u32 SPD_STORED_MIPS = 6;
constexpr VkFormat OUTPUT_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
/// A context no evaluation used for this many presents is freed (a game makes a new DLSS id per
/// nvnDlss initialisation).
constexpr u64 RETIRE_PRESENTS = 600;

constexpr VkImageSubresourceRange ALL_LEVELS{
    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
    .baseMipLevel = 0,
    .levelCount = VK_REMAINING_MIP_LEVELS,
    .baseArrayLayer = 0,
    .layerCount = 1,
};

constexpr VkMemoryBarrier MemoryBarrier(VkAccessFlags src, VkAccessFlags dst) {
    return VkMemoryBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = src,
        .dstAccessMask = dst,
    };
}

// ffxFsr3UpscalerGetJitterPhaseCount.
s32 JitterPhaseCount(u32 render_width, u32 display_width) {
    const f32 ratio = static_cast<f32>(display_width) / static_cast<f32>(render_width);
    return static_cast<s32>(8.0f * ratio * ratio);
}

// The sink has no camera for a replaced network, so FSR's depth-to-view-space conversion (which
// only scales its disocclusion thresholds) uses typical planes and a typical vertical field of
// view, as the DLSS path's constants do (nvn_dlss.cpp: near 0.1, far 1000).
constexpr f32 CAMERA_NEAR = 0.1f;
constexpr f32 CAMERA_FAR = 1000.0f;
constexpr f32 CAMERA_FOV = 60.0f * std::numbers::pi_v<f32> / 180.0f;

/// EDEN_NVN_FSR3_SHARPNESS=<0..1>: FSR's own RCAS after the upscale (1 is the sharpest); unset or
/// 0: none, as DLSS writes its output.
[[nodiscard]] f32 Sharpness() {
    static const f32 value = [] {
        const char* const text = std::getenv("EDEN_NVN_FSR3_SHARPNESS");
        if (text == nullptr || text[0] == '\0') {
            return 0.0f;
        }
        const f32 parsed = std::clamp(static_cast<f32>(std::atof(text)), 0.0f, 1.0f);
        LOG_INFO(Render_Vulkan, "[nvn] fsr3: EDEN_NVN_FSR3_SHARPNESS={}: RCAS sharpening {}",
                 text, parsed);
        return parsed;
    }();
    return value;
}

/// EDEN_NVN_FSR3_PUSH_SAMPLERS=1: the two samplers are ordinary sampler bindings pushed with every
/// dispatch instead of immutable samplers of the push descriptor set layout. In the frame
/// interpolation passes (nvn_fsr3_fi.cpp) an immutable sampler that was never written read as 0 on
/// one NVIDIA driver (2026-11-28); this switch is for comparing the upscaler's picture both ways.
/// Read once; unset or anything else: immutable samplers, as before.
[[nodiscard]] bool PushSamplers() {
    static const bool push = [] {
        const char* const text = std::getenv("EDEN_NVN_FSR3_PUSH_SAMPLERS");
        const bool on = text != nullptr && text[0] == '1' && text[1] == '\0';
        if (on) {
            LOG_INFO(Render_Vulkan, "[nvn] fsr3: samplers are pushed with each dispatch "
                                    "(EDEN_NVN_FSR3_PUSH_SAMPLERS=1)");
        }
        return on;
    }();
    return push;
}

void LogOnce(std::string line) {
    static std::mutex mutex;
    static std::set<std::string> logged;
    const std::scoped_lock lock{mutex};
    if (logged.insert(line).second) {
        LOG_WARNING(Render_Vulkan, "[nvn] fsr3: {}", line);
    }
}

struct Registry {
    std::mutex mutex;
    std::vector<std::pair<const MemoryAllocator*, std::weak_ptr<SinkFsr3>>> instances;
};

Registry& Instances() {
    static Registry registry;
    return registry;
}

[[nodiscard]] bool DeviceSupported(const Device& device) {
    if (!device.IsKhrPushDescriptorSupported() ||
        !device.IsStorageImageExtendedFormatsSupported()) {
        return false;
    }
    constexpr VkFormatFeatureFlags storage =
        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    for (const VkFormat format :
         {VK_FORMAT_R8_UNORM, VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R32_SFLOAT,
          VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT}) {
        if (!device.IsFormatSupported(format, storage, FormatType::Optimal)) {
            return false;
        }
    }
    return device.IsFormatSupported(VK_FORMAT_R32_UINT, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT,
                                    FormatType::Optimal) &&
           device.IsFormatSupported(VK_FORMAT_R32G32B32A32_SFLOAT,
                                    VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT, FormatType::Optimal) &&
           device.IsFormatSupported(VK_FORMAT_R16_SNORM,
                                    VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT,
                                    FormatType::Optimal);
}

} // Anonymous namespace

bool SinkFsr3::Enabled() {
    return Settings::NvnSinkFsr3();
}

std::shared_ptr<SinkFsr3> SinkFsr3::Create(const Device& device, MemoryAllocator& allocator) {
    if (!DeviceSupported(device)) {
        LogOnce("AMD FSR 3.1 cannot run on this device (push descriptors or a storage format is "
                "missing); the replacement falls back to its copy / FSR1 stage");
        return nullptr;
    }
    Registry& registry = Instances();
    const std::scoped_lock lock{registry.mutex};
    std::erase_if(registry.instances, [](const auto& entry) { return entry.second.expired(); });
    for (const auto& [owner, weak] : registry.instances) {
        if (owner == &allocator) {
            if (auto existing = weak.lock()) {
                return existing;
            }
        }
    }
    std::shared_ptr<SinkFsr3> created;
    try {
        created = std::make_shared<SinkFsr3>(device, allocator);
    } catch (const vk::Exception& exception) {
        LogOnce(std::string{"AMD FSR 3.1 could not start ("} + exception.what() +
                "); the replacement falls back to its copy / FSR1 stage");
        return nullptr;
    }
    registry.instances.emplace_back(&allocator, created);
    return created;
}

SinkFsr3::SinkFsr3(const Device& device_, MemoryAllocator& allocator_)
    : device{device_}, allocator{allocator_} {
    const auto sampler = [&](VkFilter filter, VkSamplerMipmapMode mipmap) {
        return device.GetLogical().CreateSampler(VkSamplerCreateInfo{
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .magFilter = filter,
            .minFilter = filter,
            .mipmapMode = mipmap,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .mipLodBias = 0.0f,
            .anisotropyEnable = VK_FALSE,
            .maxAnisotropy = 1.0f,
            .compareEnable = VK_FALSE,
            .compareOp = VK_COMPARE_OP_NEVER,
            .minLod = 0.0f,
            .maxLod = VK_LOD_CLAMP_NONE,
            .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
            .unnormalizedCoordinates = VK_FALSE,
        });
    };
    point_sampler = sampler(VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST);
    linear_sampler = sampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR);
}

SinkFsr3::~SinkFsr3() {
    // The images live on in the flights that use them; the pipelines and samplers may still be
    // bound by one in progress.
    if (!contexts.empty()) {
        void(device.GetLogical().WaitIdle());
    }
}

void SinkFsr3::Fail(const char* what, const char* detail) {
    if (!failed) {
        LOG_ERROR(Render_Vulkan,
                  "[nvn] fsr3: {} failed ({}); AMD FSR 3.1 stays off for the session, the "
                  "replacement falls back to its copy / FSR1 stage",
                  what, detail);
    }
    failed = true;
}

bool SinkFsr3::EnsurePasses(bool depth_inverted) {
    std::vector<Pass>& set = passes[depth_inverted ? 1 : 0];
    if (!set.empty()) {
        return true;
    }
    // SPD reduces with quad shuffles where the device has them in compute shaders.
    const bool quads = device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_QUAD_BIT) &&
                       (device.GetSubgroupSupportedStages() & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    struct Source {
        std::span<const Kind> kinds;
        std::span<const u32> code;
    };
    const auto pick = [&](std::span<const u32> inverted, std::span<const u32> forward) {
        return depth_inverted ? inverted : forward;
    };
    std::array<Source, PassCount> sources;
    sources[PassPrepareInputs] = {PREPARE_INPUTS, pick(FSR3_UPSCALER_PREPARE_INPUTS_COMP_SPV,
                                                       FSR3_UPSCALER_PREPARE_INPUTS_ZFWD_COMP_SPV)};
    sources[PassLumaPyramid] = {
        LUMA_PYRAMID, quads ? pick(FSR3_UPSCALER_LUMA_PYRAMID_COMP_SPV,
                                   FSR3_UPSCALER_LUMA_PYRAMID_ZFWD_COMP_SPV)
                            : pick(FSR3_UPSCALER_LUMA_PYRAMID_NOWAVE_COMP_SPV,
                                   FSR3_UPSCALER_LUMA_PYRAMID_NOWAVE_ZFWD_COMP_SPV)};
    sources[PassShadingChangePyramid] = {
        SHADING_CHANGE_PYRAMID,
        quads ? pick(FSR3_UPSCALER_SHADING_CHANGE_PYRAMID_COMP_SPV,
                     FSR3_UPSCALER_SHADING_CHANGE_PYRAMID_ZFWD_COMP_SPV)
              : pick(FSR3_UPSCALER_SHADING_CHANGE_PYRAMID_NOWAVE_COMP_SPV,
                     FSR3_UPSCALER_SHADING_CHANGE_PYRAMID_NOWAVE_ZFWD_COMP_SPV)};
    sources[PassShadingChange] = {SHADING_CHANGE, pick(FSR3_UPSCALER_SHADING_CHANGE_COMP_SPV,
                                                       FSR3_UPSCALER_SHADING_CHANGE_ZFWD_COMP_SPV)};
    sources[PassPrepareReactivity] = {PREPARE_REACTIVITY,
                                      pick(FSR3_UPSCALER_PREPARE_REACTIVITY_COMP_SPV,
                                           FSR3_UPSCALER_PREPARE_REACTIVITY_ZFWD_COMP_SPV)};
    sources[PassLumaInstability] = {LUMA_INSTABILITY,
                                    pick(FSR3_UPSCALER_LUMA_INSTABILITY_COMP_SPV,
                                         FSR3_UPSCALER_LUMA_INSTABILITY_ZFWD_COMP_SPV)};
    sources[PassAccumulate] = {ACCUMULATE, pick(FSR3_UPSCALER_ACCUMULATE_COMP_SPV,
                                                FSR3_UPSCALER_ACCUMULATE_ZFWD_COMP_SPV)};
    sources[PassAccumulateSharpen] = {ACCUMULATE,
                                      pick(FSR3_UPSCALER_ACCUMULATE_SHARPEN_COMP_SPV,
                                           FSR3_UPSCALER_ACCUMULATE_SHARPEN_ZFWD_COMP_SPV)};
    sources[PassRcas] = {RCAS, pick(FSR3_UPSCALER_RCAS_COMP_SPV, FSR3_UPSCALER_RCAS_ZFWD_COMP_SPV)};

    const std::array<VkSampler, 2> samplers{*point_sampler, *linear_sampler};
    std::vector<Pass> made(PassCount);
    try {
        const vk::Device& logical = device.GetLogical();
        for (size_t id = 0; id < PassCount; ++id) {
            const Source& source = sources[id];
            Pass& pass = made[id];
            pass.kinds = source.kinds;
            std::vector<VkDescriptorSetLayoutBinding> bindings;
            for (u32 binding = 0; binding < source.kinds.size(); ++binding) {
                const VkDescriptorType type =
                    source.kinds[binding] == Kind::Texture  ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                    : source.kinds[binding] == Kind::Image ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                           : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                bindings.push_back({
                    .binding = binding,
                    .descriptorType = type,
                    .descriptorCount = 1,
                    .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                    .pImmutableSamplers = nullptr,
                });
            }
            for (u32 index = 0; index < samplers.size(); ++index) {
                bindings.push_back({
                    .binding = 1000 + index,
                    .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
                    .descriptorCount = 1,
                    .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                    .pImmutableSamplers = PushSamplers() ? nullptr : &samplers[index],
                });
            }
            pass.set_layout = logical.CreateDescriptorSetLayout({
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                .pNext = nullptr,
                .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                .bindingCount = static_cast<u32>(bindings.size()),
                .pBindings = bindings.data(),
            });
            pass.layout = logical.CreatePipelineLayout({
                .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .setLayoutCount = 1,
                .pSetLayouts = pass.set_layout.address(),
                .pushConstantRangeCount = 0,
                .pPushConstantRanges = nullptr,
            });
            pass.module = logical.CreateShaderModule({
                .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .codeSize = static_cast<u32>(source.code.size_bytes()),
                .pCode = source.code.data(),
            });
            pass.pipeline = logical.CreateComputePipeline(
                VkComputePipelineCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .stage{
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        .pNext = nullptr,
                        .flags = 0,
                        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                        .module = *pass.module,
                        .pName = "main",
                        .pSpecializationInfo = nullptr,
                    },
                    .layout = *pass.layout,
                    .basePipelineHandle = {},
                    .basePipelineIndex = 0,
                },
                VK_NULL_HANDLE);
        }
    } catch (const vk::Exception& exception) {
        Fail("pipeline creation", exception.what());
        return false;
    }
    set = std::move(made);
    LOG_INFO(Render_Vulkan, "[nvn] fsr3: AMD FSR 3.1.4 passes made ({} depth, SPD {})",
             depth_inverted ? "reversed" : "forward", quads ? "with quad operations" : "plain");
    return true;
}

bool SinkFsr3::EnsureDecodePass() {
    if (decode_pipeline) {
        return true;
    }
    if (decode_failed) {
        return false;
    }
    try {
        const vk::Device& logical = device.GetLogical();
        const VkDescriptorSetLayoutBinding binding{
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .pImmutableSamplers = nullptr,
        };
        decode_set_layout = logical.CreateDescriptorSetLayout({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
            .bindingCount = 1,
            .pBindings = &binding,
        });
        const VkPushConstantRange push_range{
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .offset = 0,
            .size = 2 * sizeof(u32),
        };
        decode_layout = logical.CreatePipelineLayout({
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .setLayoutCount = 1,
            .pSetLayouts = decode_set_layout.address(),
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &push_range,
        });
        const std::span<const u32> code = NVN_SRGB_DECODE_COMP_SPV;
        decode_module = logical.CreateShaderModule({
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .codeSize = static_cast<u32>(code.size_bytes()),
            .pCode = code.data(),
        });
        decode_pipeline = logical.CreateComputePipeline(
            VkComputePipelineCreateInfo{
                .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .stage{
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                    .module = *decode_module,
                    .pName = "main",
                    .pSpecializationInfo = nullptr,
                },
                .layout = *decode_layout,
                .basePipelineHandle = {},
                .basePipelineIndex = 0,
            },
            VK_NULL_HANDLE);
    } catch (const vk::Exception& exception) {
        decode_failed = true;
        LOG_ERROR(Render_Vulkan, "[nvn] fsr3: the sRGB decode pass could not be made ({})",
                  exception.what());
        return false;
    }
    return true;
}

SinkFsr3::Texture SinkFsr3::MakeTexture(VkFormat format, u32 width, u32 height, u32 levels) {
    Texture texture;
    texture.image = allocator.CreateImage(VkImageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = {(std::max)(width, 1U), (std::max)(height, 1U), 1},
        .mipLevels = levels,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = static_cast<VkImageUsageFlags>(
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            (format == VK_FORMAT_R16_SNORM ? 0 : VK_IMAGE_USAGE_STORAGE_BIT)),
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    });
    const auto view = [&](u32 base_level, u32 level_count) {
        return device.GetLogical().CreateImageView(VkImageViewCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .image = *texture.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = format,
            .components{},
            .subresourceRange{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = base_level,
                .levelCount = level_count,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        });
    };
    texture.view = view(0, levels);
    if (levels > 1) {
        for (u32 level = 0; level < levels; ++level) {
            texture.levels.push_back(view(level, 1));
        }
    }
    return texture;
}

std::shared_ptr<SinkFsr3::Resources> SinkFsr3::MakeResources(VkExtent2D render,
                                                             VkExtent2D upscale) {
    const u32 rw = render.width;
    const u32 rh = render.height;
    const u32 uw = upscale.width;
    const u32 uh = upscale.height;
    auto r = std::make_shared<Resources>();
    for (size_t i = 0; i < 2; ++i) {
        r->accumulation[i] = MakeTexture(VK_FORMAT_R8_UNORM, rw, rh);
        r->luma[i] = MakeTexture(VK_FORMAT_R16_SFLOAT, rw, rh);
        // The pass files declare the luma history as rgba8 (the SDK allocates RGBA16F, which a
        // storage format qualifier does not match); allocate what the shaders store.
        r->luma_history[i] = MakeTexture(VK_FORMAT_R8G8B8A8_UNORM, rw, rh);
        r->internal_upscaled[i] = MakeTexture(VK_FORMAT_R16G16B16A16_SFLOAT, uw, uh);
    }
    r->farthest_depth = MakeTexture(VK_FORMAT_R16_SFLOAT, rw, rh);
    r->shading_change = MakeTexture(VK_FORMAT_R8_UNORM, rw / 2, rh / 2);
    r->new_locks = MakeTexture(VK_FORMAT_R8_UNORM, uw, uh);
    const u32 spd_levels =
        static_cast<u32>(std::floor(std::log2(static_cast<f32>((std::max)(rw / 2, rh / 2))))) + 1;
    r->spd_mips = MakeTexture(VK_FORMAT_R16G16_SFLOAT, rw / 2, rh / 2,
                              (std::max)(spd_levels, SPD_STORED_MIPS));
    r->farthest_depth_mip1 = MakeTexture(VK_FORMAT_R16_SFLOAT, rw / 2, rh / 2);
    r->dilated_motion_vectors = MakeTexture(VK_FORMAT_R16G16_SFLOAT, rw, rh);
    r->dilated_depth = MakeTexture(VK_FORMAT_R32_SFLOAT, rw, rh);
    r->previous_nearest_depth = MakeTexture(VK_FORMAT_R32_UINT, rw, rh);
    r->dilated_reactive_masks = MakeTexture(VK_FORMAT_R8G8B8A8_UNORM, rw, rh);
    r->frame_info = MakeTexture(VK_FORMAT_R32G32B32A32_SFLOAT, 1, 1);
    r->spd_atomic = MakeTexture(VK_FORMAT_R32_UINT, 1, 1);
    r->lanczos_lut = MakeTexture(VK_FORMAT_R16_SNORM, 128, 1);
    r->default_reactive = MakeTexture(VK_FORMAT_R8_UNORM, 1, 1);
    r->zero_motion = MakeTexture(VK_FORMAT_R16G16_SFLOAT, rw, rh);
    r->far_depth = MakeTexture(VK_FORMAT_R32_SFLOAT, rw, rh);
    r->output = MakeTexture(OUTPUT_FORMAT, uw, uh);
    return r;
}

void SinkFsr3::RetireIdleContexts(u64 present, u32 keep) {
    if (present < last_retire_present + RETIRE_PRESENTS) {
        return;
    }
    last_retire_present = present;
    std::erase_if(contexts, [&](const auto& entry) {
        return entry.first != keep && present > entry.second.last_present + RETIRE_PRESENTS;
    });
}

void SinkFsr3::Dispatch(vk::CommandBuffer cmd, const Pass& pass, VkBuffer uniforms,
                        std::span<const Bound> bound, u32 groups_x, u32 groups_y) const {
    std::array<VkDescriptorImageInfo, 18> images;
    std::array<VkDescriptorBufferInfo, 18> buffers;
    std::array<VkWriteDescriptorSet, 18> writes;
    u32 count = static_cast<u32>((std::min)(bound.size(), pass.kinds.size()));
    for (u32 binding = 0; binding < count; ++binding) {
        const Kind kind = pass.kinds[binding];
        VkWriteDescriptorSet& write = writes[binding];
        write = VkWriteDescriptorSet{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = nullptr,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = binding,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .pImageInfo = nullptr,
            .pBufferInfo = nullptr,
            .pTexelBufferView = nullptr,
        };
        if (kind == Kind::Uniform) {
            buffers[binding] = VkDescriptorBufferInfo{
                .buffer = uniforms,
                .offset = bound[binding].offset,
                .range = bound[binding].size,
            };
            write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            write.pBufferInfo = &buffers[binding];
        } else {
            images[binding] = VkDescriptorImageInfo{
                .sampler = VK_NULL_HANDLE,
                .imageView = bound[binding].view,
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            };
            write.descriptorType = kind == Kind::Image ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                       : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            write.pImageInfo = &images[binding];
        }
    }
    if (PushSamplers()) {
        // s_PointClamp (1000) and s_LinearClamp (1001), pushed with the rest.
        const std::array<VkSampler, 2> samplers{*point_sampler, *linear_sampler};
        for (u32 index = 0; index < samplers.size(); ++index) {
            images[count] = VkDescriptorImageInfo{
                .sampler = samplers[index],
                .imageView = VK_NULL_HANDLE,
                .imageLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            };
            writes[count] = VkWriteDescriptorSet{
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .pNext = nullptr,
                .dstSet = VK_NULL_HANDLE,
                .dstBinding = 1000 + index,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
                .pImageInfo = &images[count],
                .pBufferInfo = nullptr,
                .pTexelBufferView = nullptr,
            };
            ++count;
        }
    }
    cmd.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *pass.pipeline);
    cmd.PushDescriptorSetKHR(VK_PIPELINE_BIND_POINT_COMPUTE, *pass.layout, 0,
                             std::span<const VkWriteDescriptorSet>{writes.data(), count});
    cmd.Dispatch(groups_x, groups_y, 1);
    // The next pass reads what this one wrote (everything stays in GENERAL).
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        MemoryBarrier(VK_ACCESS_SHADER_WRITE_BIT,
                                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT));
}

VkImage SinkFsr3::OutputImage(u32 viewport) const {
    const std::scoped_lock lock{mutex};
    const auto it = contexts.find(viewport);
    return it != contexts.end() && it->second.resources ? *it->second.resources->output.image
                                                        : VkImage{VK_NULL_HANDLE};
}

bool SinkFsr3::Evaluate(vk::CommandBuffer cmd, const SinkDlss::Inputs& in,
                        std::vector<std::shared_ptr<void>>& keepalive) {
    if (failed) {
        return false;
    }
    if (!in.color.Valid() || in.color.width == 0 || in.color.height == 0 || in.output.width == 0 ||
        in.output.height == 0 || in.viewport == 0) {
        return false;
    }
    const VkExtent2D render{in.color.width, in.color.height};
    if (render.width > in.output.width || render.height > in.output.height) {
        LogOnce(fmt::format("{}x{} -> {}x{} shrinks the picture, which FSR 3.1 does not do: the "
                            "copy / FSR1 stage writes those frames",
                            render.width, render.height, in.output.width, in.output.height));
        return false;
    }
    // The passes read their inputs from texel (0, 0): a rectangle elsewhere in its image is the
    // other stage's.
    if (in.color.x != 0 || in.color.y != 0) {
        LogOnce("the scene colour's rectangle does not start at its image's corner: the copy / "
                "FSR1 stage writes those frames");
        return false;
    }
    const auto usable = [&](const SinkDlss::Image& image, const char* name) {
        if (!image.Valid()) {
            return false;
        }
        if (image.x != 0 || image.y != 0 || image.width != render.width ||
            image.height != render.height) {
            LogOnce(fmt::format("the {} ({}x{} at {},{}) is not the scene's {}x{} at its image's "
                                "corner: FSR 3.1 runs without it",
                                name, image.width, image.height, image.x, image.y, render.width,
                                render.height));
            return false;
        }
        return true;
    };
    const bool has_depth = usable(in.depth, "depth");
    const bool has_motion = usable(in.motion_vectors, "motion vector image");

    const std::scoped_lock lock{mutex};
    if (!EnsurePasses(in.depth_inverted)) {
        return false;
    }
    const std::vector<Pass>& set = passes[in.depth_inverted ? 1 : 0];
    RetireIdleContexts(in.present, in.viewport);
    const auto [context_it, fresh] = contexts.try_emplace(in.viewport);
    Context& context = context_it->second;

    // The images: made for the largest render size seen (a game's dynamic resolution moves the
    // render size every few frames; FSR takes any size up to the one its images were made for,
    // so the history survives the steps) and for the output size.
    if (!context.resources || render.width > context.max_render.width ||
        render.height > context.max_render.height ||
        in.output.width != context.upscale.width || in.output.height != context.upscale.height) {
        const VkExtent2D max_render{
            (std::max)(render.width, context.resources && in.output.width == context.upscale.width
                                         ? context.max_render.width
                                         : 0u),
            (std::max)(render.height,
                       context.resources && in.output.height == context.upscale.height
                           ? context.max_render.height
                           : 0u)};
        try {
            context.resources = MakeResources(max_render, in.output);
        } catch (const vk::Exception& exception) {
            context.resources.reset();
            Fail("image creation", exception.what());
            return false;
        }
        context.max_render = max_render;
        context.upscale = in.output;
        context.first_execution = true;
        context.frame_parity = 0;
        context.far_depth_cleared = false;
        LOG_INFO(Render_Vulkan,
                 "[nvn] fsr3: context {}x{} (images for up to {}x{}) -> {}x{} (viewport {:#x}, "
                 "{} colour, depth {}{}, motion {})",
                 render.width, render.height, max_render.width, max_render.height,
                 in.output.width, in.output.height, in.viewport, in.hdr ? "HDR" : "LDR",
                 has_depth ? "scene" : "far plane", in.depth_inverted ? " (reversed)" : "",
                 has_motion ? "given" : "zero");
    }
    const std::shared_ptr<Resources> resources = context.resources;
    Resources& r = *resources;
    keepalive.push_back(resources);

    const bool first = context.first_execution;
    // The history: the caller's flag, new images, a new depth direction or a gap of more than two
    // presents (a menu, a load).
    // Without motion vectors the history cannot follow anything that moves and FSR smears it
    // (seen in Kirby Air Riders, whose camera the sink does not find): every frame then starts a
    // new history, which leaves FSR's spatial upscale of the frame.
    const bool reset = in.reset || first || !has_motion ||
                       context.depth_inverted != in.depth_inverted ||
                       in.present > context.last_present + 2;
    if (!has_motion) {
        LogOnce("no motion vectors for this picture: FSR 3.1 upscales each frame on its own (no "
                "history)");
    }
    context.first_execution = false;
    context.depth_inverted = in.depth_inverted;

    const auto now = std::chrono::steady_clock::now();
    const f32 frame_time_ms =
        context.last_time ? std::chrono::duration<f32, std::milli>(now - *context.last_time).count()
                          : 1000.0f / 60.0f;
    context.last_time = now;

    const s32 rw = static_cast<s32>(render.width);
    const s32 rh = static_cast<s32>(render.height);
    const s32 uw = static_cast<s32>(in.output.width);
    const s32 uh = static_cast<s32>(in.output.height);
    const f32 sharpness = Sharpness();
    const bool sharpen = sharpness > 0.0f;

    // Constants, as fsr3upscalerDispatch computes them.
    Constants constants{};
    constants.render_size = {rw, rh};
    constants.previous_render_size = first ? constants.render_size : context.previous_render_size;
    constants.upscale_size = {uw, uh};
    constants.previous_upscale_size =
        first ? constants.upscale_size : context.previous_upscale_size;
    constants.max_render_size = {static_cast<s32>(context.max_render.width),
                                 static_cast<s32>(context.max_render.height)};
    constants.max_upscale_size = constants.upscale_size;
    {
        // setupDeviceDepthToViewSpaceDepthParams: reversed depth with an infinite far plane, or
        // forward depth between the typical planes.
        const f32 aspect = static_cast<f32>(rw) / static_cast<f32>(rh);
        const f32 cot_half_fov = std::cos(0.5f * CAMERA_FOV) / std::sin(0.5f * CAMERA_FOV);
        if (in.depth_inverted) {
            constants.device_to_view_depth[0] = -1.0f * (0.0f + FLT_EPSILON);
            constants.device_to_view_depth[1] = CAMERA_NEAR;
        } else {
            const f32 q = CAMERA_FAR / (CAMERA_NEAR - CAMERA_FAR);
            constants.device_to_view_depth[0] = -1.0f * q;
            constants.device_to_view_depth[1] = q * CAMERA_NEAR;
        }
        constants.device_to_view_depth[2] = 1.0f / (cot_half_fov / aspect);
        constants.device_to_view_depth[3] = 1.0f / cot_half_fov;
        constants.tan_half_fov = std::tan(std::atan(std::tan(CAMERA_FOV * 0.5f) * aspect));
    }
    constants.jitter = in.jitter;
    constants.previous_jitter = first ? in.jitter : context.previous_jitter;
    // The motion vectors times the caller's scale are normalized (Streamline's mvecScale), which
    // is what FSR's scale makes of them too (pixels over the render size).
    constants.motion_vector_scale = has_motion
                                        ? std::array<f32, 2>{in.motion_scale[0], in.motion_scale[1]}
                                        : std::array<f32, 2>{1.0f, 1.0f};
    constants.downscale_factor = {static_cast<f32>(rw) / static_cast<f32>(uw),
                                  static_cast<f32>(rh) / static_cast<f32>(uh)};
    // Motion vectors that include the jitter: ffx_fsr3upscaler.cpp cancels the two frames'
    // jitter (FFX_FSR3UPSCALER_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION).
    if (has_motion && in.motion_vectors_jittered && !first) {
        constants.motion_vector_jitter_cancellation = {
            (context.previous_jitter[0] - in.jitter[0]) / static_cast<f32>(rw),
            (context.previous_jitter[1] - in.jitter[1]) / static_cast<f32>(rh)};
    }
    const s32 phase_count = JitterPhaseCount(render.width, in.output.width);
    if (reset || context.jitter_phase_count == 0.0f) {
        context.jitter_phase_count = static_cast<f32>(phase_count);
    } else if (static_cast<f32>(phase_count) > context.jitter_phase_count) {
        context.jitter_phase_count += 1.0f;
    } else if (static_cast<f32>(phase_count) < context.jitter_phase_count) {
        context.jitter_phase_count -= 1.0f;
    }
    constants.jitter_phase_count = context.jitter_phase_count;
    constants.delta_time = std::clamp(frame_time_ms / 1000.0f, 0.0f, 1.0f);
    constants.delta_pre_exposure = 1.0f;
    constants.view_space_to_meters = 1.0f;
    context.frame_index = reset ? 0.0f : context.frame_index + 1.0f;
    constants.frame_index = context.frame_index;
    // The SDK's defaults (FFX_FSR3UPSCALER_CONFIGURE_UPSCALE_KEY_*).
    constants.velocity_factor = 1.0f;
    constants.reactiveness_scale = 1.0f;
    constants.shading_change_scale = 1.0f;
    constants.accumulation_added_per_frame = 1.0f / 3.0f;
    constants.min_disocclusion_accumulation = -1.0f / 3.0f;
    context.previous_render_size = constants.render_size;
    context.previous_upscale_size = constants.upscale_size;
    context.previous_jitter = in.jitter;
    context.last_present = in.present;

    // ffxSpdSetup over the whole render area.
    const u32 spd_groups_x = (render.width - 1) / 64 + 1;
    const u32 spd_groups_y = (render.height - 1) / 64 + 1;
    const SpdConstants spd{
        .mips = static_cast<u32>((std::min)(
            std::floor(std::log2(static_cast<f32>((std::max)(render.width, render.height)))),
            12.0f)),
        .num_work_groups = spd_groups_x * spd_groups_y,
        .work_group_offset = {0, 0},
        .render_size = {render.width, render.height},
    };
    RcasConstants rcas{};
    FSR::FsrRcasCon(rcas.config.data(), 2.0f - 2.0f * sharpness);

    // The evaluation's constants (and, the first time, the Lanczos table) in one small buffer
    // that lives as long as the flight.
    std::array<s16, 128> lanczos{};
    if (first) {
        // FSR's Lanczos-2 table (fsr3upscalerCreate).
        for (size_t i = 0; i < lanczos.size(); ++i) {
            const f32 x = 2.0f * static_cast<f32>(i) / static_cast<f32>(lanczos.size() - 1);
            const f32 pi_x = std::numbers::pi_v<f32> * x;
            const f32 y = std::abs(x) < FLT_EPSILON
                              ? 1.0f
                              : (std::sin(pi_x) / pi_x) * (std::sin(0.5f * pi_x) / (0.5f * pi_x));
            lanczos[i] = static_cast<s16>(std::round(y * 32767.0f));
        }
    }
    const VkDeviceSize alignment = (std::max<VkDeviceSize>)(device.GetUniformBufferAlignment(), 16);
    const VkDeviceSize slot = Common::AlignUp(VkDeviceSize{sizeof(Constants)}, alignment);
    const VkDeviceSize spd_slot = Common::AlignUp(VkDeviceSize{sizeof(SpdConstants)}, alignment);
    const VkDeviceSize rcas_slot = Common::AlignUp(VkDeviceSize{sizeof(RcasConstants)}, alignment);
    const VkDeviceSize lut_offset = slot + spd_slot + rcas_slot;
    std::shared_ptr<vk::Buffer> uniform_buffer;
    try {
        uniform_buffer = std::make_shared<vk::Buffer>(allocator.CreateBuffer(
            VkBufferCreateInfo{
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .size = lut_offset + sizeof(lanczos),
                .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .queueFamilyIndexCount = 0,
                .pQueueFamilyIndices = nullptr,
            },
            MemoryUsage::Upload));
    } catch (const vk::Exception& exception) {
        context.first_execution = true; // nothing was recorded
        Fail("buffer creation", exception.what());
        return false;
    }
    const std::span<u8> mapped = uniform_buffer->Mapped();
    if (mapped.size() < lut_offset + sizeof(lanczos)) {
        context.first_execution = true;
        Fail("buffer creation", "the constants' buffer is not mapped");
        return false;
    }
    std::memcpy(mapped.data(), &constants, sizeof(constants));
    std::memcpy(mapped.data() + slot, &spd, sizeof(spd));
    std::memcpy(mapped.data() + slot + spd_slot, &rcas, sizeof(rcas));
    std::memcpy(mapped.data() + lut_offset, lanczos.data(), sizeof(lanczos));
    uniform_buffer->Flush();
    keepalive.push_back(uniform_buffer);
    const VkBuffer uniforms = **uniform_buffer;
    const Bound cb_fsr{.offset = 0, .size = sizeof(Constants)};
    const Bound cb_spd{.offset = slot, .size = sizeof(SpdConstants)};
    const Bound cb_rcas{.offset = slot + spd_slot, .size = sizeof(RcasConstants)};

    // Clears: everything when the images are new, the history on a reset, and the per-frame
    // scratch (previous nearest depth, the SPD counter and mips) always.
    const size_t p = context.frame_parity;
    const size_t q = p ^ 1;
    const VkImage nearest_depth = *r.previous_nearest_depth.image;
    std::vector<VkImage> clear_zero{*r.spd_atomic.image, *r.spd_mips.image};
    std::vector<VkImage> clear_frame_info;
    if (reset) {
        clear_zero.push_back(*r.accumulation[p].image);
        clear_frame_info.push_back(*r.frame_info.image);
    }
    std::vector<VkImage> initialize;
    if (first) {
        for (const auto* textures :
             {&r.accumulation, &r.luma, &r.luma_history, &r.internal_upscaled}) {
            for (const Texture& texture : *textures) {
                initialize.push_back(*texture.image);
            }
        }
        for (const Texture* texture :
             {&r.farthest_depth, &r.shading_change, &r.new_locks, &r.spd_mips,
              &r.farthest_depth_mip1, &r.dilated_motion_vectors, &r.dilated_depth,
              &r.previous_nearest_depth, &r.dilated_reactive_masks, &r.frame_info, &r.spd_atomic,
              &r.lanczos_lut, &r.default_reactive, &r.zero_motion, &r.far_depth, &r.output}) {
            initialize.push_back(*texture->image);
        }
        clear_zero = initialize;
        std::erase(clear_zero, *r.lanczos_lut.image);
        std::erase(clear_zero, *r.frame_info.image);
        std::erase(clear_zero, nearest_depth);
        std::erase(clear_zero, *r.far_depth.image);
        clear_frame_info = {*r.frame_info.image};
    }
    const bool clear_far_depth =
        !has_depth && (!context.far_depth_cleared || context.far_depth_inverted != in.depth_inverted);

    // The inputs come from the game's draws and dispatches (the caller ordered them after their
    // writers); our images from the last evaluation and its blit.
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                        MemoryBarrier(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                          VK_ACCESS_TRANSFER_READ_BIT |
                                          VK_ACCESS_TRANSFER_WRITE_BIT));
    if (!initialize.empty()) {
        std::vector<VkImageMemoryBarrier> barriers;
        for (const VkImage image : initialize) {
            barriers.push_back(VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image,
                .subresourceRange = ALL_LEVELS,
            });
        }
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                            {}, {}, barriers);
        const VkBufferImageCopy copy{
            .bufferOffset = lut_offset,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
            .imageOffset{0, 0, 0},
            .imageExtent{128, 1, 1},
        };
        cmd.CopyBufferToImage(uniforms, *r.lanczos_lut.image, VK_IMAGE_LAYOUT_GENERAL, copy);
    }
    for (const VkImage image : clear_zero) {
        cmd.ClearColorImage(image, VK_IMAGE_LAYOUT_GENERAL, VkClearColorValue{}, ALL_LEVELS);
    }
    {
        // The reconstructed previous depth collects the nearest depth with an atomic max
        // (reversed) or min (forward): it starts at the far plane's bits.
        VkClearColorValue value{};
        value.uint32[0] = in.depth_inverted ? 0u : 0x3f800000u; // 0.0f : 1.0f
        cmd.ClearColorImage(nearest_depth, VK_IMAGE_LAYOUT_GENERAL, value, ALL_LEVELS);
    }
    for (const VkImage image : clear_frame_info) {
        VkClearColorValue value{};
        value.float32[0] = -1.0f;
        value.float32[1] = 1.0f;
        cmd.ClearColorImage(image, VK_IMAGE_LAYOUT_GENERAL, value, ALL_LEVELS);
    }
    if (clear_far_depth) {
        VkClearColorValue value{};
        value.float32[0] = in.depth_inverted ? 0.0f : 1.0f;
        cmd.ClearColorImage(*r.far_depth.image, VK_IMAGE_LAYOUT_GENERAL, value, ALL_LEVELS);
        context.far_depth_cleared = true;
        context.far_depth_inverted = in.depth_inverted;
    }
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                        MemoryBarrier(VK_ACCESS_TRANSFER_WRITE_BIT,
                                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT));

    const auto tex = [](const Texture& texture) { return Bound{.view = *texture.view}; };
    const auto mip = [&](u32 level) {
        return Bound{.view = *r.spd_mips.levels[(std::min)(
                         level, static_cast<u32>(r.spd_mips.levels.size() - 1))]};
    };
    const Bound color{.view = in.color.view};
    const Bound depth = has_depth ? Bound{.view = in.depth.view} : tex(r.far_depth);
    const Bound motion = has_motion ? Bound{.view = in.motion_vectors.view} : tex(r.zero_motion);
    const Bound exposure = tex(r.frame_info); // FSR's own exposure (auto exposure)
    const Bound current_luma = tex(r.luma[p]);
    const auto groups = [](s32 size, u32 tile) {
        return (static_cast<u32>(size) + tile - 1) / tile;
    };
    const auto run = [&](size_t id, std::initializer_list<Bound> bound, u32 groups_x,
                         u32 groups_y) {
        Dispatch(cmd, set[id], uniforms, std::span<const Bound>{bound.begin(), bound.size()},
                 groups_x, groups_y);
    };

    run(PassPrepareInputs,
        {motion, depth, color, tex(r.dilated_motion_vectors), tex(r.dilated_depth),
         tex(r.previous_nearest_depth), tex(r.farthest_depth), current_luma, cb_fsr},
        groups(rw, 8), groups(rh, 8));
    run(PassLumaPyramid,
        {current_luma, tex(r.farthest_depth), tex(r.spd_atomic), tex(r.frame_info), mip(0), mip(1),
         mip(2), mip(3), mip(4), mip(5), tex(r.farthest_depth_mip1), cb_fsr, cb_spd},
        spd_groups_x, spd_groups_y);
    run(PassShadingChangePyramid,
        {current_luma, tex(r.luma[q]), tex(r.dilated_motion_vectors), exposure, tex(r.spd_atomic),
         mip(0), mip(1), mip(2), mip(3), mip(4), mip(5), cb_fsr, cb_spd},
        spd_groups_x, spd_groups_y);
    run(PassShadingChange, {tex(r.spd_mips), tex(r.shading_change), cb_fsr}, groups(rw / 2, 8),
        groups(rh / 2, 8));
    run(PassPrepareReactivity,
        {tex(r.previous_nearest_depth), tex(r.dilated_motion_vectors), tex(r.dilated_depth),
         tex(r.default_reactive), tex(r.default_reactive), tex(r.accumulation[p]),
         tex(r.shading_change), current_luma, exposure, tex(r.dilated_reactive_masks),
         tex(r.new_locks), tex(r.accumulation[q]), cb_fsr},
        groups(rw, 8), groups(rh, 8));
    run(PassLumaInstability,
        {exposure, tex(r.dilated_reactive_masks), tex(r.dilated_motion_vectors), tex(r.frame_info),
         tex(r.luma_history[p]), tex(r.farthest_depth_mip1), current_luma, tex(r.luma_history[q]),
         tex(r.farthest_depth), cb_fsr},
        groups(rw, 8), groups(rh, 8));
    run(sharpen ? PassAccumulateSharpen : PassAccumulate,
        {exposure, tex(r.dilated_reactive_masks), tex(r.dilated_motion_vectors),
         tex(r.internal_upscaled[p]), tex(r.lanczos_lut), tex(r.farthest_depth_mip1), current_luma,
         tex(r.farthest_depth), color, tex(r.internal_upscaled[q]), tex(r.output),
         tex(r.new_locks), cb_fsr},
        groups(uw, 8), groups(uh, 8));
    if (sharpen) {
        run(PassRcas, {exposure, tex(r.internal_upscaled[q]), tex(r.output), cb_fsr, cb_rcas},
            groups(uw, 16), groups(uh, 16));
    }
    context.frame_parity = static_cast<u32>(q);

    if (in.decode_srgb_output && EnsureDecodePass()) {
        // The replaced network stores linear colour from its display-encoded input: decode the
        // output in place (nvn_srgb_decode.comp), as the DLSS path does.
        const VkDescriptorImageInfo picture_info{
            .sampler = VK_NULL_HANDLE,
            .imageView = *r.output.view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        };
        const std::array<VkWriteDescriptorSet, 1> writes{{{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = nullptr,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = 0,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo = &picture_info,
            .pBufferInfo = nullptr,
            .pTexelBufferView = nullptr,
        }}};
        const std::array<u32, 2> size{in.output.width, in.output.height};
        cmd.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *decode_pipeline);
        cmd.PushDescriptorSetKHR(VK_PIPELINE_BIND_POINT_COMPUTE, *decode_layout, 0, writes);
        cmd.PushConstants(*decode_layout, VK_SHADER_STAGE_COMPUTE_BIT, size);
        cmd.Dispatch((in.output.width + 7) / 8, (in.output.height + 7) / 8, 1);
    }
    // The passes' writes before the caller's transfer read of the output.
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                        MemoryBarrier(VK_ACCESS_SHADER_WRITE_BIT,
                                      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT));
    {
        namespace Status = VideoCommon::Nvn::UpscalerStatus;
        Status::Note(Status::Stage::Fsr3, has_motion,
                     in.viewport == NETWORK_VIEWPORT ? Status::Slot::Network : Status::Slot::Game);
    }
    ++evaluations;
    if (evaluations % 600 == 0) {
        LOG_INFO(Render_Vulkan, "[nvn] fsr3: {} evaluations ({}x{} -> {}x{}{})", evaluations,
                 render.width, render.height, in.output.width, in.output.height,
                 reset ? ", reset" : "");
    }
    return true;
}

} // namespace Vulkan::Nvn
