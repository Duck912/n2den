// SPDX-FileCopyrightText: Copyright 2026 n2den Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstdlib>
#include <span>
#include <string_view>

#include "common/hdr.h"
#include "common/logging.h"
#include "common/settings.h"
#include "video_core/renderer_vulkan/nvn/nvn_dlss.h"
#include "video_core/renderer_vulkan/nvn/nvn_frame_gen.h"
#include "video_core/host_shaders/nvn_fg_hudless_comp_spv.h"
#include "video_core/renderer_vulkan/nvn/nvn_fsr3_fi.h"
#include "video_core/renderer_vulkan/vk_present_manager.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace Vulkan::Nvn {

namespace {

using Clock = std::chrono::steady_clock;

/// Presents a HUD-less picture is still given for after the last one with a HUD layer: the
/// generator resets its history whenever the HUD-less picture comes or goes.
constexpr u32 HUD_HOLD_PRESENTS = 60;
/// HUD layer alpha below this is HUD (1: no HUD).
constexpr f32 HUD_ALPHA_THRESHOLD = 0.98f;
/// The storage format the HUD-less picture is written in (exact for 8- and 10-bit frames once
/// blitted into the frame's format) and the push descriptors of its pass.
constexpr VkFormat HUD_WORK_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr u32 HUD_BINDINGS = 3;

/// nvn_fg_hudless.comp's push constants.
struct HudConstants {
    std::array<s32, 2> frame_size;
    std::array<s32, 2> rect_origin;
    std::array<s32, 2> rect_size;
    u32 flags;
    f32 threshold;
};
static_assert(sizeof(HudConstants) == 32);
constexpr u32 HUD_FLAG_LAYER = 1u;
constexpr u32 HUD_FLAG_FLIP_ROWS = 2u;
constexpr u32 HUD_FLAG_DEBUG = 4u;

/// Frame time given to the generator when the measured one is not plausible.
constexpr f32 DEFAULT_FRAME_TIME_MS = 16.667f;
/// The real frame's delay after the made one: half the smoothed interval between real presents,
/// within these bounds; the first presents after a reset use DEFAULT_HALF_INTERVAL_MS.
constexpr f64 MIN_HALF_INTERVAL_MS = 2.0;
constexpr f64 MAX_HALF_INTERVAL_MS = 25.0;
constexpr f64 DEFAULT_HALF_INTERVAL_MS = 8.333;
/// Intervals averaged before the smoothed one is used, and the average's weight of a new one.
constexpr u32 MIN_INTERVAL_SAMPLES = 3;
constexpr f64 INTERVAL_WEIGHT = 0.1;
/// Intervals at or over this are pauses (a load, the window in the background), not frames.
constexpr f64 MAX_INTERVAL_MS = 100.0;
/// Presents between statistics lines.
constexpr u64 STATS_PRESENTS = 600;

constexpr VkImageSubresourceRange COLOR_RANGE{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

[[nodiscard]] f64 Milliseconds(Clock::duration duration) {
    return std::chrono::duration<f64, std::milli>(duration).count();
}

} // Anonymous namespace

bool FrameGenHudMaskEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_NVN_FG_HUD_MASK");
        if (value == nullptr || value[0] == '\0') {
            return true;
        }
        const bool on = value[0] != '0';
        LOG_INFO(Render_Vulkan, "[nvn] fg: EDEN_NVN_FG_HUD_MASK={}: HUD-less picture {}", value,
                 on ? "on" : "off");
        return on;
    }();
    return enabled && Settings::NvnFrameGenFsr3();
}

/// The HUD-less picture's compute pass (nvn_fg_hudless.comp).
struct PresentFrameGen::HudPass {
    vk::DescriptorSetLayout set_layout;
    vk::PipelineLayout pipeline_layout;
    vk::ShaderModule module;
    vk::Pipeline pipeline;
    /// Linear, clamped: the layer is sampled at the frame pixel's place in it. Pushed with the
    /// descriptors (combined image samplers), never immutable.
    vk::Sampler sampler;
};

/// The HUD-less picture of one frame size and format: written as HUD_WORK_FORMAT, then blitted
/// into `output` (the frame's format, what the generator requires).
struct PresentFrameGen::HudImages {
    VkExtent2D extent{};
    VkFormat format{VK_FORMAT_UNDEFINED};
    vk::Image work;
    vk::ImageView work_view;
    vk::Image output;
    vk::ImageView output_view;
};

PresentFrameGen::PresentFrameGen()
    : show{[] {
          // EDEN_NVN_FG_SHOW: which frames are shown (for screenshots that must hold a made one).
          const char* const value = std::getenv("EDEN_NVN_FG_SHOW");
          if (value == nullptr || value[0] == '\0') {
              return Show::Both;
          }
          const std::string_view text{value};
          if (text == "generated") {
              LOG_INFO(Render_Vulkan, "[nvn] fg: EDEN_NVN_FG_SHOW=generated: a present that made "
                                      "a frame shows only the made frame");
              return Show::Generated;
          }
          if (text == "real") {
              LOG_INFO(Render_Vulkan, "[nvn] fg: EDEN_NVN_FG_SHOW=real: frames are made but only "
                                      "the real frames are shown");
              return Show::Real;
          }
          LOG_WARNING(Render_Vulkan,
                      "[nvn] fg: EDEN_NVN_FG_SHOW={} is not generated or real: both are shown",
                      value);
          return Show::Both;
      }()},
      hud_debug{[] {
          const char* const value = std::getenv("EDEN_NVN_FG_DEBUG");
          const bool on = value != nullptr && std::string_view{value} == "hudmask";
          if (on) {
              LOG_INFO(Render_Vulkan, "[nvn] fg: EDEN_NVN_FG_DEBUG=hudmask: the HUD-less "
                                      "picture tints the HUD mask red and is shown as the real "
                                      "frame");
          }
          return on;
      }()} {}

PresentFrameGen::~PresentFrameGen() = default;

size_t PresentFrameGen::Process(const std::shared_ptr<SinkFsr3Fi>& generator,
                                const Device& device, MemoryAllocator& allocator, Frame& frame,
                                const PixelRect& picture, const HudLayer& hud, u64 present,
                                const PresentRecording& recording, size_t max_extra_frames) {
    active_this_present = false;
    current.reset();
    // The switch is Settings::NvnFrameGenFsr3(): the developer variable EDEN_NVN_FRAME_GEN=1
    // only. The frame_gen setting does not turn it on and is reported once per type.
    const bool requested = Settings::NvnFrameGenFsr3();
    if (!requested) {
        const Settings::FrameGenType type = Settings::values.frame_gen_type.GetValue();
        if (ClassifyPresentFrameGen(Settings::values.frame_gen.GetValue(), type) ==
                PresentFrameGenAction::NotApplied &&
            not_applied_warning.ShouldWarn(type)) {
            LOG_WARNING(Render_Vulkan,
                        "[nvn] frame generation ({}) is not available on NVN-HLE; the frames are "
                        "presented as they are",
                        FrameGenTypeName(type));
        }
    } else if (!generator && !unavailable_warned) {
        unavailable_warned = true;
        LOG_WARNING(Render_Vulkan, "[nvn] fg: frame generation is on but AMD FSR 3.1 frame "
                                   "interpolation cannot run (see the line above); the frames are "
                                   "presented as they are");
    }
    if (!requested || !generator || recording.keepalive == nullptr) {
        was_active = false;
        return 0;
    }
    if (!started_logged) {
        started_logged = true;
        LOG_INFO(Render_Vulkan, "[nvn] fg: AMD FSR 3.1 frame generation on (2x: one made frame "
                                "half a game frame before each real one)");
        // TODO(frame-gen pacing): the display's refresh rate is not known here. With a FIFO
        // swapchain below about 1.8x the game's frame rate, two presents per game frame halve the
        // game's speed; generation should then be skipped.
        LOG_WARNING(Render_Vulkan,
                    "[nvn] fg: the display's refresh rate is not checked: with vsync (FIFO) on a "
                    "display below about twice the game's frame rate the game slows down");
    }
    if (frame.source_encoding == Common::Hdr::Encoding::ScRgbLinear) {
        // The generator takes display-encoded UNORM values or PQ codes, not linear float.
        if (!scrgb_warned) {
            scrgb_warned = true;
            LOG_WARNING(Render_Vulkan, "[nvn] fg: the frame is linear scRGB: no frames are made");
        }
        was_active = false;
        force_reset = true;
        return 0;
    }
    active_this_present = true;
    ++stats.presents;
    const Clock::time_point now = Clock::now();
    f32 frame_time_ms = DEFAULT_FRAME_TIME_MS;
    if (was_active) {
        const f64 elapsed = Milliseconds(now - last_generate);
        if (elapsed > 0.0 && elapsed < MAX_INTERVAL_MS) {
            frame_time_ms = static_cast<f32>(elapsed);
        }
    }
    last_generate = now;
    // A new history: generation just switched on, or the frame or the picture's place changed.
    const bool reset = !was_active || force_reset || frame.width != last_width ||
                       frame.height != last_height || frame.format != last_format ||
                       !(picture == last_picture);
    was_active = true;
    force_reset = false;
    last_width = frame.width;
    last_height = frame.height;
    last_format = frame.format;
    last_picture = picture;
    if (reset) {
        interval_samples = 0;
    }

    const vk::CommandBuffer cmdbuf = recording.cmdbuf;
    // Every writer of the frame (blit, passes, final FSR) before the generator samples it.
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           0,
                           VkImageMemoryBarrier{
                               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                               .pNext = nullptr,
                               .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                               .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT,
                               .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                               .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = *frame.image,
                               .subresourceRange = COLOR_RANGE,
                           });
    SinkFsr3Fi::PresentInputs in;
    in.color = SinkDlss::Image{
        .image = *frame.image,
        .view = *frame.image_view,
        .format = frame.format,
        // As PresentManager::RecreateFrame makes it.
        .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                 (frame.storage_view ? VK_IMAGE_USAGE_STORAGE_BIT : VkImageUsageFlags{0}),
        .size = {frame.width, frame.height},
        .x = picture.x,
        .y = picture.y,
        .width = picture.width,
        .height = picture.height,
    };
    in.pq = frame.source_encoding == Common::Hdr::Encoding::Pq2020;
    // The HUD-less picture (FrameGenHudMaskEnabled): made from the game's HUD layer when one was
    // drawn in this present, and for HUD_HOLD_PRESENTS presents after the last one as a plain
    // copy of the frame, so the generator (which resets when it comes or goes) does not flip
    // between the two modes while a HUD flickers.
    const bool layer_now = hud.view != VK_NULL_HANDLE && FrameGenHudMaskEnabled();
    if (layer_now) {
        ++stats.window_hud_layer;
        hud_hold = HUD_HOLD_PRESENTS;
    }
    const bool hud_wanted = layer_now || hud_hold > 0;
    if (!layer_now && hud_hold > 0) {
        --hud_hold;
    }
    if (hud_wanted && in.pq) {
        if (!hud_pq_warned) {
            hud_pq_warned = true;
            LOG_INFO(Render_Vulkan, "[nvn] fg: the frame is HDR10 PQ: no HUD-less picture (the "
                                    "made frames interpolate the HUD)");
        }
    } else if (hud_wanted && !hud_failed) {
        const HudLayer layer = layer_now ? hud : HudLayer{};
        in.hudless = RecordHudless(cmdbuf, device, allocator, frame, picture, layer,
                                   *recording.keepalive);
        if (in.hudless.Valid()) {
            ++stats.window_hudless;
        }
    }
    in.frame_time_ms = frame_time_ms;
    in.reset = reset;
    in.present = present;
    const bool made = generator->Generate(cmdbuf, in, *recording.keepalive);
    recording.keepalive->push_back(generator);
    if (hud_debug && in.hudless.Valid()) {
        // EDEN_NVN_FG_DEBUG=hudmask: the real frame shows the HUD-less picture (the mask tinted
        // red); the generator already read the frame as it was.
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0,
                               VkMemoryBarrier{
                                   .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                   .pNext = nullptr,
                                   .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                                   .dstAccessMask =
                                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                               });
        const VkImageCopy whole{
            .srcSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .srcOffset = {0, 0, 0},
            .dstSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstOffset = {0, 0, 0},
            .extent = {frame.width, frame.height, 1},
        };
        cmdbuf.CopyImage(in.hudless.image, VK_IMAGE_LAYOUT_GENERAL, *frame.image,
                         VK_IMAGE_LAYOUT_GENERAL, whole);
    }
    // The generator's accesses to the frame (it keeps a copy as the next interval's start) before
    // the overlay draws into it and the swapchain copy reads it.
    const VkMemoryBarrier generated{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           0, generated);
    if (!made) {
        return 0;
    }
    ++stats.made;
    if (show == Show::Real) {
        return 0;
    }
    if (max_extra_frames == 0) {
        ++stats.acquire_failed;
        return 0;
    }
    current = generator;
    return 1;
}

bool PresentFrameGen::EnsureHudPass(const Device& device) {
    if (hud_pass) {
        return true;
    }
    if (hud_failed) {
        return false;
    }
    if (!device.IsKhrPushDescriptorSupported() || device.MaxPushDescriptors() < HUD_BINDINGS) {
        hud_failed = true;
        LOG_WARNING(Render_Vulkan, "[nvn] fg: no push descriptors on this device: no HUD-less "
                                   "picture (the made frames interpolate the HUD)");
        return false;
    }
    try {
        auto pass = std::make_shared<HudPass>();
        const vk::Device& logical = device.GetLogical();
        // 0 the frame, 1 the HUD layer (combined image samplers, the sampler pushed with them),
        // 2 the HUD-less picture.
        const std::array<VkDescriptorSetLayoutBinding, HUD_BINDINGS> bindings{{
            {
                .binding = 0,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                .pImmutableSamplers = nullptr,
            },
            {
                .binding = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                .pImmutableSamplers = nullptr,
            },
            {
                .binding = 2,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                .pImmutableSamplers = nullptr,
            },
        }};
        pass->set_layout = logical.CreateDescriptorSetLayout({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
            .bindingCount = static_cast<u32>(bindings.size()),
            .pBindings = bindings.data(),
        });
        const VkPushConstantRange push_range{
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .offset = 0,
            .size = sizeof(HudConstants),
        };
        pass->pipeline_layout = logical.CreatePipelineLayout({
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .setLayoutCount = 1,
            .pSetLayouts = pass->set_layout.address(),
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &push_range,
        });
        const std::span<const u32> code = NVN_FG_HUDLESS_COMP_SPV;
        pass->module = logical.CreateShaderModule({
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .codeSize = static_cast<u32>(code.size_bytes()),
            .pCode = code.data(),
        });
        pass->pipeline = logical.CreateComputePipeline(
            VkComputePipelineCreateInfo{
                .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .stage{
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                    .module = *pass->module,
                    .pName = "main",
                    .pSpecializationInfo = nullptr,
                },
                .layout = *pass->pipeline_layout,
                .basePipelineHandle = {},
                .basePipelineIndex = 0,
            },
            VK_NULL_HANDLE);
        pass->sampler = logical.CreateSampler({
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .magFilter = VK_FILTER_LINEAR,
            .minFilter = VK_FILTER_LINEAR,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .mipLodBias = 0.0f,
            .anisotropyEnable = VK_FALSE,
            .maxAnisotropy = 1.0f,
            .compareEnable = VK_FALSE,
            .compareOp = VK_COMPARE_OP_NEVER,
            .minLod = 0.0f,
            .maxLod = 0.0f,
            .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
            .unnormalizedCoordinates = VK_FALSE,
        });
        hud_pass = std::move(pass);
    } catch (const vk::Exception& exception) {
        hud_failed = true;
        LOG_ERROR(Render_Vulkan, "[nvn] fg: the HUD-less picture's pass could not be made ({}): "
                                 "no HUD-less picture",
                  exception.what());
        return false;
    }
    return true;
}

SinkDlss::Image PresentFrameGen::RecordHudless(vk::CommandBuffer cmdbuf, const Device& device,
                                               MemoryAllocator& allocator, const Frame& frame,
                                               const PixelRect& picture, const HudLayer& hud,
                                               std::vector<std::shared_ptr<void>>& keepalive) {
    switch (frame.format) {
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
        break;
    default:
        // The pass reads and the blit writes the stored values as they are: UNORM frames only.
        if (!hud_format_warned) {
            hud_format_warned = true;
            LOG_WARNING(Render_Vulkan,
                        "[nvn] fg: the frame format {} is not a UNORM format the HUD-less "
                        "picture handles: none",
                        static_cast<u32>(frame.format));
        }
        return {};
    }
    if (!EnsureHudPass(device)) {
        return {};
    }
    constexpr VkImageUsageFlags OUTPUT_USAGE = VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                               VK_IMAGE_USAGE_SAMPLED_BIT;
    try {
        if (!hud_images || hud_images->extent.width != frame.width ||
            hud_images->extent.height != frame.height || hud_images->format != frame.format) {
            // The previous images (another size or format) live on in the flights that used them.
            auto images = std::make_shared<HudImages>();
            images->extent = {frame.width, frame.height};
            images->format = frame.format;
            const auto make_image = [&](VkFormat format, VkImageUsageFlags usage, vk::Image& image,
                                        vk::ImageView& view) {
                image = allocator.CreateImage(VkImageCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .imageType = VK_IMAGE_TYPE_2D,
                    .format = format,
                    .extent = {frame.width, frame.height, 1},
                    .mipLevels = 1,
                    .arrayLayers = 1,
                    .samples = VK_SAMPLE_COUNT_1_BIT,
                    .tiling = VK_IMAGE_TILING_OPTIMAL,
                    .usage = usage,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                    .queueFamilyIndexCount = 0,
                    .pQueueFamilyIndices = nullptr,
                    .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                });
                view = device.GetLogical().CreateImageView(VkImageViewCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .image = *image,
                    .viewType = VK_IMAGE_VIEW_TYPE_2D,
                    .format = format,
                    .components{},
                    .subresourceRange = COLOR_RANGE,
                });
            };
            make_image(HUD_WORK_FORMAT,
                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, images->work,
                       images->work_view);
            make_image(frame.format, OUTPUT_USAGE, images->output, images->output_view);
            hud_images = std::move(images);
        }
    } catch (const vk::Exception& exception) {
        hud_failed = true;
        LOG_ERROR(Render_Vulkan, "[nvn] fg: the HUD-less picture's images could not be made ({}): "
                                 "no HUD-less picture",
                  exception.what());
        return {};
    }
    const HudImages& images = *hud_images;
    keepalive.push_back(hud_pass);
    keepalive.push_back(hud_images);
    // Both images are rewritten whole every present: their old contents are not needed, only the
    // earlier presents' reads (the generator's) finished.
    const std::array<VkImageMemoryBarrier, 2> to_general{{
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *images.work,
            .subresourceRange = COLOR_RANGE,
        },
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *images.output,
            .subresourceRange = COLOR_RANGE,
        },
    }};
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, {}, {}, to_general);
    const bool layer = hud.view != VK_NULL_HANDLE;
    const VkDescriptorImageInfo frame_info{
        .sampler = *hud_pass->sampler,
        .imageView = *frame.image_view,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    };
    // Without a layer (the hold after the last one) the frame stands in: never read.
    const VkDescriptorImageInfo layer_info{
        .sampler = *hud_pass->sampler,
        .imageView = layer ? hud.view : *frame.image_view,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    };
    const VkDescriptorImageInfo output_info{
        .sampler = VK_NULL_HANDLE,
        .imageView = *images.work_view,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    };
    const auto write = [](u32 binding, VkDescriptorType type, const VkDescriptorImageInfo& info) {
        return VkWriteDescriptorSet{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = nullptr,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = binding,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = type,
            .pImageInfo = &info,
            .pBufferInfo = nullptr,
            .pTexelBufferView = nullptr,
        };
    };
    const std::array<VkWriteDescriptorSet, HUD_BINDINGS> writes{{
        write(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, frame_info),
        write(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, layer_info),
        write(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, output_info),
    }};
    const HudConstants constants{
        .frame_size = {static_cast<s32>(frame.width), static_cast<s32>(frame.height)},
        .rect_origin = {static_cast<s32>(picture.x), static_cast<s32>(picture.y)},
        .rect_size = {static_cast<s32>((std::max)(picture.width, 1u)),
                      static_cast<s32>((std::max)(picture.height, 1u))},
        .flags = (layer ? HUD_FLAG_LAYER : 0u) |
                 (layer && hud.flip_rows ? HUD_FLAG_FLIP_ROWS : 0u) |
                 (hud_debug ? HUD_FLAG_DEBUG : 0u),
        .threshold = HUD_ALPHA_THRESHOLD,
    };
    cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *hud_pass->pipeline);
    cmdbuf.PushDescriptorSetKHR(VK_PIPELINE_BIND_POINT_COMPUTE, *hud_pass->pipeline_layout, 0,
                                writes);
    cmdbuf.PushConstants(*hud_pass->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, constants);
    cmdbuf.Dispatch((frame.width + 7) / 8, (frame.height + 7) / 8, 1);
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                           VkImageMemoryBarrier{
                               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                               .pNext = nullptr,
                               .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                               .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                               .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                               .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = *images.work,
                               .subresourceRange = COLOR_RANGE,
                           });
    // Into the frame's format (RGBA -> BGRA, 16-bit float -> 8 / 10-bit UNORM), 1:1.
    const VkImageBlit blit{
        .srcSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .srcOffsets = {{0, 0, 0},
                       {static_cast<s32>(frame.width), static_cast<s32>(frame.height), 1}},
        .dstSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstOffsets = {{0, 0, 0},
                       {static_cast<s32>(frame.width), static_cast<s32>(frame.height), 1}},
    };
    cmdbuf.BlitImage(*images.work, VK_IMAGE_LAYOUT_GENERAL, *images.output,
                     VK_IMAGE_LAYOUT_GENERAL, blit, VK_FILTER_NEAREST);
    // Its writes before the generator's reads (sampled, copied).
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                           VkImageMemoryBarrier{
                               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                               .pNext = nullptr,
                               .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                               .dstAccessMask =
                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                               .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                               .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = *images.output,
                               .subresourceRange = COLOR_RANGE,
                           });
    return SinkDlss::Image{
        .image = *images.output,
        .view = *images.output_view,
        .format = frame.format,
        .usage = OUTPUT_USAGE,
        .size = {frame.width, frame.height},
        .x = picture.x,
        .y = picture.y,
        .width = picture.width,
        .height = picture.height,
    };
}

void PresentFrameGen::GenerateInto(vk::CommandBuffer cmdbuf, Frame& destination,
                                   size_t generation) {
    static_cast<void>(generation);
    if (!current) {
        return;
    }
    const VkImage source = current->OutputImage();
    const VkFormat source_format = current->OutputFormat();
    // The frame's earlier contents are not needed (its presentation finished: GetRenderFrame
    // waited for it), only its layout for the transfer.
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                           VkImageMemoryBarrier{
                               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                               .pNext = nullptr,
                               .srcAccessMask = 0,
                               .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                               .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                               .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = *destination.image,
                               .subresourceRange = COLOR_RANGE,
                           });
    // The made frame has the size of the frame Process got, which GenerateFrames checked
    // `destination` against.
    const u32 width = (std::min)(last_width, destination.width);
    const u32 height = (std::min)(last_height, destination.height);
    if (source_format == destination.format) {
        const VkImageCopy copy{
            .srcSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .srcOffset = {0, 0, 0},
            .dstSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstOffset = {0, 0, 0},
            .extent = {width, height, 1},
        };
        cmdbuf.CopyImage(source, VK_IMAGE_LAYOUT_GENERAL, *destination.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, copy);
    } else {
        // Another UNORM layout of the same values (RGBA / BGRA, 8 / 10 bit): the blit converts,
        // 1:1, nearest.
        const VkImageBlit blit{
            .srcSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .srcOffsets = {{0, 0, 0},
                           {static_cast<s32>(width), static_cast<s32>(height), 1}},
            .dstSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstOffsets = {{0, 0, 0},
                           {static_cast<s32>(width), static_cast<s32>(height), 1}},
        };
        cmdbuf.BlitImage(source, VK_IMAGE_LAYOUT_GENERAL, *destination.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, blit, VK_FILTER_NEAREST);
    }
    // The present manager expects the frame in GENERAL; the overlay draws into it next.
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                           VkImageMemoryBarrier{
                               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                               .pNext = nullptr,
                               .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                               .dstAccessMask =
                                   VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                               .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = *destination.image,
                               .subresourceRange = COLOR_RANGE,
                           });
}

PresentFrameGen::HandOver PresentFrameGen::PlanHandOver(size_t generated_count) {
    HandOver hand_over;
    if (!active_this_present) {
        return hand_over;
    }
    active_this_present = false;
    const Clock::time_point now = Clock::now();
    if (last_hand_over != Clock::time_point{}) {
        const f64 interval = Milliseconds(now - last_hand_over);
        if (interval > 0.0 && interval < MAX_INTERVAL_MS) {
            smoothed_interval_ms =
                interval_samples == 0
                    ? interval
                    : smoothed_interval_ms + INTERVAL_WEIGHT * (interval - smoothed_interval_ms);
            ++interval_samples;
            stats.window_interval_ms += interval;
            ++stats.window_intervals;
        }
    }
    last_hand_over = now;
    // Every frame through the present thread, so the real frame's wait never holds the replay.
    hand_over.present_thread = true;
    if (generated_count != 0) {
        ++stats.shown_made;
        if (show == Show::Generated) {
            hand_over.discard_real = true;
        } else {
            const f64 half = interval_samples >= MIN_INTERVAL_SAMPLES
                                 ? std::clamp(smoothed_interval_ms * 0.5, MIN_HALF_INTERVAL_MS,
                                              MAX_HALF_INTERVAL_MS)
                                 : DEFAULT_HALF_INTERVAL_MS;
            hand_over.real_not_before =
                now + std::chrono::duration_cast<Clock::duration>(
                          std::chrono::duration<f64, std::milli>(half));
        }
    }
    if (!hand_over.discard_real) {
        ++stats.shown_real;
    }
    if (stats.presents % STATS_PRESENTS == 0) {
        LogStats();
    }
    return hand_over;
}

void PresentFrameGen::LogStats() {
    const f64 average = stats.window_intervals != 0
                            ? stats.window_interval_ms / static_cast<f64>(stats.window_intervals)
                            : 0.0;
    LOG_INFO(Render_Vulkan,
             "[nvn] fg: presents {} made {} shown made {} real {} real interval {:.2f} ms "
             "(smoothed {:.2f} ms) extra frame not acquired {}, last window: HUD layer {} "
             "HUD-less {}",
             stats.presents, stats.made, stats.shown_made, stats.shown_real, average,
             smoothed_interval_ms, stats.acquire_failed, stats.window_hud_layer,
             stats.window_hudless);
    stats.window_interval_ms = 0.0;
    stats.window_intervals = 0;
    stats.window_hud_layer = 0;
    stats.window_hudless = 0;
}

} // namespace Vulkan::Nvn
