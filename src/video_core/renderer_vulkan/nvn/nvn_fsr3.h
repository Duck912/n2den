// SPDX-FileCopyrightText: Copyright 2026 n2den contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// AMD FidelityFX Super Resolution 3.1 (the FSR 3.1.4 upscaler of FidelityFX SDK v1.1.4, shaders in
// externals/FidelityFX-SDK, compiled by host_shaders) recorded on the NVN-HLE sink's own command
// buffer, in place of a game's upscaling network or of the game's own DLSS evaluation. The stand-in
// for SinkDlss (nvn_dlss.h) on GPUs without DLSS: it takes the same inputs (SinkDlss::Inputs: the
// scene colour, depth, motion vectors and jitter) and needs no vendor library. The host side
// follows the SDK's ffx_fsr3upscaler.cpp: the same passes, internal images and constants.

#pragma once

#include <array>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/nvn/nvn_dlss.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {
class Device;
class MemoryAllocator;
} // namespace Vulkan

namespace Vulkan::Nvn {

class SinkFsr3 {
public:
    /// The sink evaluates FSR 3.1 where it would evaluate DLSS: EDEN_NVN_FSR3=1, or the NVN-HLE
    /// upscaler setting Fsr3 when the variable is unset (Settings::NvnSinkFsr3).
    [[nodiscard]] static bool Enabled();

    /// The SinkFsr3 for `allocator` (one per NVN context, shared by its queues), made on first
    /// use. Null (with one log line) when the device lacks what the passes need.
    [[nodiscard]] static std::shared_ptr<SinkFsr3> Create(const Device& device,
                                                          MemoryAllocator& allocator);

    SinkFsr3(const Device& device, MemoryAllocator& allocator);
    ~SinkFsr3();
    SinkFsr3(const SinkFsr3&) = delete;
    SinkFsr3& operator=(const SinkFsr3&) = delete;

    /// Records one evaluation into `cmd` (outside a render pass), as SinkDlss::Evaluate: on true
    /// the result is in OutputImage(in.viewport), RGBA16F, in.output's size, GENERAL layout, its
    /// writes made visible to transfer reads. False when it cannot run for these inputs (logged
    /// once per reason): nothing was written and the caller writes the output with another stage.
    bool Evaluate(vk::CommandBuffer cmd, const SinkDlss::Inputs& in,
                  std::vector<std::shared_ptr<void>>& keepalive);

    [[nodiscard]] VkImage OutputImage(u32 viewport) const;

    /// A pipeline or an image could not be made: FSR 3.1 is off for the session.
    [[nodiscard]] bool Failed() const noexcept {
        return failed;
    }

    /// The viewport of a replaced network (no game id): never 0.
    [[nodiscard]] u32 NetworkViewport() const noexcept {
        return NETWORK_VIEWPORT;
    }

    static constexpr u32 NETWORK_VIEWPORT = 0x46533301; // "FS3", 1

    enum class Kind : u8 { Texture, Image, Uniform };

private:
    struct Texture {
        vk::Image image;
        vk::ImageView view;                ///< every level
        std::vector<vk::ImageView> levels; ///< one view per level, for images with mips
    };
    /// One context's images: kept alive by the flights that use them.
    struct Resources {
        // Ping-pong pairs, indexed by frame parity like the SDK's resource tables.
        std::array<Texture, 2> accumulation;
        std::array<Texture, 2> luma;
        std::array<Texture, 2> luma_history;
        std::array<Texture, 2> internal_upscaled;
        Texture farthest_depth; ///< also the luma instability (the SDK aliases them)
        Texture shading_change;
        Texture new_locks;
        Texture spd_mips;
        Texture farthest_depth_mip1;
        Texture dilated_motion_vectors;
        Texture dilated_depth;
        Texture previous_nearest_depth;
        Texture dilated_reactive_masks;
        Texture frame_info;
        Texture spd_atomic;
        Texture lanczos_lut;
        Texture default_reactive;
        Texture zero_motion; ///< for inputs without motion vectors
        Texture far_depth;   ///< for inputs without a depth
        Texture output;
    };
    /// One viewport: the images and the history's bookkeeping.
    struct Context {
        std::shared_ptr<Resources> resources;
        VkExtent2D max_render{}; ///< what the render-size images were made for
        VkExtent2D upscale{};
        std::array<s32, 2> previous_render_size{};
        std::array<s32, 2> previous_upscale_size{};
        std::array<f32, 2> previous_jitter{};
        f32 jitter_phase_count{};
        f32 frame_index{};
        u32 frame_parity{};
        bool first_execution{true};
        bool depth_inverted{};
        bool far_depth_inverted{};
        bool far_depth_cleared{};
        u64 last_present{};
        std::optional<std::chrono::steady_clock::time_point> last_time;
    };
    struct Pass {
        vk::DescriptorSetLayout set_layout;
        vk::PipelineLayout layout;
        vk::ShaderModule module;
        vk::Pipeline pipeline;
        std::span<const Kind> kinds;
    };
    /// A descriptor of a dispatch: an image view, or a range of the evaluation's uniform buffer.
    struct Bound {
        VkImageView view{};
        VkDeviceSize offset{};
        VkDeviceSize size{};
    };

    Texture MakeTexture(VkFormat format, u32 width, u32 height, u32 levels = 1);
    std::shared_ptr<Resources> MakeResources(VkExtent2D render, VkExtent2D upscale);
    /// The passes for one depth direction (made on first use); false when they cannot be made.
    bool EnsurePasses(bool depth_inverted);
    bool EnsureDecodePass();
    void Dispatch(vk::CommandBuffer cmd, const Pass& pass, VkBuffer uniforms,
                  std::span<const Bound> bound, u32 groups_x, u32 groups_y) const;
    void RetireIdleContexts(u64 present, u32 keep);
    void Fail(const char* what, const char* detail);

    const Device& device;
    MemoryAllocator& allocator;
    mutable std::mutex mutex;
    vk::Sampler point_sampler;
    vk::Sampler linear_sampler;
    /// [depth inverted][pass]
    std::array<std::vector<Pass>, 2> passes;
    std::map<u32, Context> contexts;
    u64 last_retire_present{};
    u64 evaluations{};
    bool failed{};
    vk::DescriptorSetLayout decode_set_layout;
    vk::PipelineLayout decode_layout;
    vk::ShaderModule decode_module;
    vk::Pipeline decode_pipeline;
    bool decode_failed{};
};

} // namespace Vulkan::Nvn
