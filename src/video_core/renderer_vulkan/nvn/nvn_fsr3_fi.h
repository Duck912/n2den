// SPDX-FileCopyrightText: Copyright 2026 n2den contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// AMD FidelityFX Super Resolution 3.1 frame generation (the frame interpolation and optical flow
// passes of FidelityFX SDK v1.1.4, shaders in externals/FidelityFX-SDK, compiled by host_shaders)
// recorded on the NVN-HLE sink's own command buffers: one made frame halfway between the previous
// presented frame and this one. No vendor library is loaded. The host side follows the SDK's
// ffx_frameinterpolation.cpp and ffx_opticalflow.cpp (the same passes, internal images and
// constants); the way the passes are driven from a present path (own previous-colour copy, the
// reconstruct-and-dilate pass run here because no FSR upscaler is required, the rounded-up flow
// grid) follows Longshot's gpu/vk/vk_fsr3fi.cpp (GPL-3.0).
//
// Two calls a game frame, as the SDK's "prepare" and "dispatch" are split:
//  - Prepare, where the temporal upscaler evaluates (nvn_upscale.cpp): the scene's depth and
//    motion vectors are valid only there. It makes this backend's own dilated copies.
//  - Generate, at the present (nvn_exec.cpp), with the frame as it is shown but before the host
//    overlay: optical flow over this and the previous frame's colour, then the interpolation.
// A present without a Prepare (a menu, a 2D screen, a frame with no camera) makes no frame and
// starts a new history.

#pragma once

#include <array>
#include <memory>
#include <vector>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/nvn/nvn_dlss.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {
class Device;
class MemoryAllocator;
} // namespace Vulkan

namespace Vulkan::Nvn {

class SinkFsr3Fi {
public:
    /// Frames are generated: Settings::NvnFrameGenFsr3().
    [[nodiscard]] static bool Enabled();

    /// The SinkFsr3Fi for `allocator` (one per NVN context, shared by its queues and by the
    /// present), made on first use. Null (with one log line) when the device lacks what the passes
    /// need.
    [[nodiscard]] static std::shared_ptr<SinkFsr3Fi> Create(const Device& device,
                                                           MemoryAllocator& allocator);

    /// The scene of one game frame, as the temporal upscaler was given it.
    struct SceneInputs {
        /// The scene depth; its rectangle (x, y, width, height) is the render rectangle. GENERAL
        /// layout, ordered after its writers.
        SinkDlss::Image depth;
        /// Motion to the previous frame (RG16F, the render rectangle's size, pointing from this
        /// frame's position to the previous frame's, x right / y down). Invalid: zero motion.
        SinkDlss::Image motion;
        /// Streamline's mvecScale, as SinkDlss::Inputs::motion_scale: the vectors times it are
        /// normalized (so times the render size they are render pixels).
        std::array<f32, 2> motion_scale{1.0f, 1.0f};
        /// This frame's sample offset in render pixels (x right, y down); the motion vectors do
        /// not contain it.
        std::array<f32, 2> jitter{};
        bool depth_inverted{}; ///< 1 at the near plane
        /// The scene's camera, from its unjittered projection: the stored depth of a surface at
        /// view distance v (> 0 in front of the camera) is depth_a + depth_b / v (depth_b > 0
        /// with depth_inverted), and the tangents of half the horizontal and vertical field of
        /// view (1 / P[0][0], 1 / P[1][1]). Not valid: typical values are used (near 0.1, far
        /// 1000, 60 degrees vertical, the render rectangle's aspect), as nvn_fsr3.cpp does.
        f32 depth_a{};
        f32 depth_b{};
        f32 tan_half_fov_x{};
        f32 tan_half_fov_y{};
        bool camera_valid{};
        /// The scene's history is gone (the upscaler's reset: a cut, a load, no camera pair).
        bool reset{};
        /// The sink's present counter (impl.presents_recorded) this scene is shown in.
        u64 present{};
    };

    /// Records the once-a-game-frame scene passes into `cmd` (outside a render pass; binds compute
    /// pipelines and push descriptors). False when it cannot run for these inputs (logged once per
    /// reason): the present of this frame then makes no frame.
    bool Prepare(vk::CommandBuffer cmd, const SceneInputs& in,
                 std::vector<std::shared_ptr<void>>& keepalive);

    /// The frame of one present.
    struct PresentInputs {
        /// The frame as it is shown, without the host overlay: the whole image at the display
        /// size, in the format it is presented in (UNORM display-encoded values, or HDR10 PQ
        /// codes). Its rectangle (x, y, width, height) is where the game's picture lies in it (the
        /// letterbox): only that rectangle is interpolated, the rest is copied. GENERAL layout,
        /// sampled usage, ordered after its writers.
        SinkDlss::Image color;
        /// The same frame before the game drew its HUD, processed the same way and in the same
        /// format and size. Invalid: none (the HUD moves with the scene under it).
        SinkDlss::Image hudless;
        bool pq{};                   ///< the values are HDR10 PQ codes
        f32 max_luminance_nits{1000.0f}; ///< for PQ
        /// Wall time since the previous present of a game frame.
        f32 frame_time_ms{16.667f};
        /// The picture's history is gone for a reason the scene does not know (the window or the
        /// picture rectangle changed, a present was skipped).
        bool reset{};
        /// The sink's present counter of this present.
        u64 present{};
    };

    /// Records the optical flow and interpolation passes into `cmd` (outside a render pass) and
    /// keeps `in.color` as the next interval's start. True: OutputImage() holds the frame halfway
    /// between the previous present's colour and this one, the display size, OutputFormat(),
    /// GENERAL layout, its writes made visible to transfer reads. False (nothing to show: no
    /// Prepare for this present, a reset, the first frame, sizes that changed; logged once per
    /// reason where it is a fault): the caller presents the real frame alone. Called every present
    /// while frame generation is on, also when it is expected to return false, so the history
    /// stays right.
    bool Generate(vk::CommandBuffer cmd, const PresentInputs& in,
                  std::vector<std::shared_ptr<void>>& keepalive);

    [[nodiscard]] VkImage OutputImage() const;
    [[nodiscard]] VkFormat OutputFormat() const;

    /// A pipeline or an image could not be made: frame generation is off for the session.
    [[nodiscard]] bool Failed() const noexcept;

    SinkFsr3Fi(const Device& device, MemoryAllocator& allocator);
    ~SinkFsr3Fi();
    SinkFsr3Fi(const SinkFsr3Fi&) = delete;
    SinkFsr3Fi& operator=(const SinkFsr3Fi&) = delete;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace Vulkan::Nvn
