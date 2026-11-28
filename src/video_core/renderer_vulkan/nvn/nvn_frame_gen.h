// SPDX-FileCopyrightText: Copyright 2026 n2den Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "video_core/vulkan_common/vulkan.h"

#include "common/common_types.h"
#include "common/settings_enums.h"
#include "video_core/renderer_vulkan/nvn/nvn_dlss.h"
#include "video_core/renderer_vulkan/nvn/nvn_features.h"
#include "video_core/renderer_vulkan/nvn/nvn_screenshot.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {
class Device;
class MemoryAllocator;
struct Frame;
} // namespace Vulkan

namespace Vulkan::Nvn {

class SinkFsr3Fi;

/// Frame generation keeps the game's HUD out of the made frames with a HUD-less picture made from
/// the game's HUD layer (PresentFrameGen::HudLayer): Settings::NvnFrameGenFsr3() and
/// EDEN_NVN_FG_HUD_MASK (0 off, else on; on when unset). The layer is only looked for with a camera
/// layout that has one (SinkTemporal::UiLayer).
[[nodiscard]] bool FrameGenHudMaskEnabled();

/// What the replay's present does about the frame generation settings of the current frame.
enum class PresentFrameGenAction {
    Off,         ///< Frame generation is off.
    Dlss,        ///< DLSS frame generation (not implemented on NVN-HLE; never returned).
    Interpolate, ///< FSR3: the made frame is presented before the real one.
    NotApplied,  ///< Frame generation of this type is not part of NVN-HLE (FrameGenTypeSupported).
};

[[nodiscard]] constexpr PresentFrameGenAction ClassifyPresentFrameGen(
    bool frame_gen_enabled, Settings::FrameGenType type) {
    if (!frame_gen_enabled) {
        return PresentFrameGenAction::Off;
    }
    if (!FrameGenTypeSupported(type)) {
        return PresentFrameGenAction::NotApplied;
    }
    return PresentFrameGenAction::Interpolate;
}

[[nodiscard]] constexpr const char* FrameGenTypeName(Settings::FrameGenType type) {
    switch (type) {
    case Settings::FrameGenType::Lsfg:
        return "Lsfg";
    case Settings::FrameGenType::Fsr3:
        return "Fsr3";
    }
    return "unknown";
}

/// Reports a type the HLE path does not apply once per type: the first present that sees it, and
/// again only after the user switched to another unsupported type.
class NotAppliedWarning {
public:
    [[nodiscard]] bool ShouldWarn(Settings::FrameGenType type) {
        if (warned == type) {
            return false;
        }
        warned = type;
        return true;
    }

private:
    std::optional<Settings::FrameGenType> warned;
};

/// The replay's lend of one present: where its work is recorded and how long it lives.
struct PresentRecording {
    vk::CommandBuffer cmdbuf;
    /// Sequence number of the submission carrying `cmdbuf`, and the non-blocking query of whether
    /// a submission has completed on the GPU.
    u64 seq{};
    std::function<bool(u64)> is_complete;
    /// Objects kept alive until the submission completes.
    std::vector<std::shared_ptr<void>>* keepalive{};
};

/// Frame generation of the frames the replay presents: AMD FSR 3.1 frame interpolation, 2x
/// (SinkFsr3Fi, Settings::NvnFrameGenFsr3()). For each game frame one made frame, halfway between
/// the previous picture and this one, is presented half a game frame before the real one.
///  - RecordPresent calls Process with the frame as it is shown, before the host overlay: it
///    records SinkFsr3Fi::Generate (every present while generation is on, also when no scene was
///    prepared, so the generator's history stays right) and says whether a frame was made.
///  - GenerateFrames acquires one more frame and GenerateInto copies the made frame into it; the
///    host overlay is then recorded on both frames, so it is never interpolated.
///  - ExecutePresent asks PlanHandOver how to hand the frames over: the made frame at once, the
///    real one not before half the smoothed interval between real presents, both through the
///    present thread (Frame::not_before, Frame::via_present_thread).
/// Lossless Scaling is not applied (one warning per type); there is no DLSS frame generation.
/// EDEN_NVN_FG_SHOW=generated shows only the made frames (presents that made one), =real only the
/// real frames (Generate still runs, no frame is copied).
///
/// Replay thread only.
class PresentFrameGen {
public:
    PresentFrameGen();
    ~PresentFrameGen();

    /// The game's HUD layer of this present (FrameGenHudMaskEnabled; Kirby Air Riders draws its
    /// HUD into a layer whose alpha is the scene's transmittance). `view` null: none was drawn in
    /// this present. Readable (GENERAL, ordered after its writers) when Process records.
    struct HudLayer {
        VkImageView view{};
        bool flip_rows{}; ///< the present flips the picture's rows (the layer's are the source's)
    };

    /// Records Generate into `recording.cmdbuf` for `frame` (GENERAL, its final picture without
    /// the overlay; `picture` is where the game's picture lies in it) and returns how many frames
    /// to generate into frames GenerateFrames acquires: 1 when a frame was made and one more frame
    /// can be acquired (`max_extra_frames`), else 0. `generator` null: generation is off or cannot
    /// run (nothing is recorded). `present` is impl.presents_recorded, the counter Prepare got.
    /// With a HUD layer (and for HUD_HOLD_PRESENTS presents after the last one) a HUD-less
    /// picture is made first (nvn_fg_hudless.comp, images from `allocator`) and given to Generate.
    size_t Process(const std::shared_ptr<SinkFsr3Fi>& generator, const Device& device,
                   MemoryAllocator& allocator, Frame& frame, const PixelRect& picture,
                   const HudLayer& hud, u64 present, const PresentRecording& recording,
                   size_t max_extra_frames);

    /// Copies the frame Process made into `destination` (another frame of the same size), left in
    /// GENERAL as the present manager expects. `generation` is 0 (2x).
    void GenerateInto(vk::CommandBuffer cmdbuf, Frame& destination, size_t generation);

    /// GenerateFrames could not use an extra frame (the window changed size in between).
    void NoteAcquireFailed() {
        ++stats.acquire_failed;
    }

    /// How ExecutePresent hands this present's frames over.
    struct HandOver {
        /// Frame::not_before of the real frame (the default: at once).
        std::chrono::steady_clock::time_point real_not_before{};
        bool discard_real{};    ///< EDEN_NVN_FG_SHOW=generated: the real frame is not shown
        bool present_thread{};  ///< Frame::via_present_thread of every frame of this present
    };
    /// Called once per present that has a frame, right before the frames are handed over, with
    /// the number of frames GenerateFrames made. All defaults while generation is off.
    [[nodiscard]] HandOver PlanHandOver(size_t generated_count);

    /// Brackets the queue submission of the frame. No-ops.
    void RenderSubmitStart() {}
    void RenderSubmitEnd() {}

private:
    enum class Show { Both, Generated, Real };
    struct HudPass;
    struct HudImages;

    void LogStats();
    /// The HUD-less picture of `frame` into hud_images (frame format and size, GENERAL); invalid
    /// when it cannot be made (logged once).
    SinkDlss::Image RecordHudless(vk::CommandBuffer cmdbuf, const Device& device,
                                  MemoryAllocator& allocator, const Frame& frame,
                                  const PixelRect& picture, const HudLayer& hud,
                                  std::vector<std::shared_ptr<void>>& keepalive);
    bool EnsureHudPass(const Device& device);

    NotAppliedWarning not_applied_warning;
    bool unavailable_warned{};
    bool scrgb_warned{};
    bool started_logged{};
    const Show show;
    /// Generation ran in the last present (Process), and for the present being recorded.
    bool was_active{};
    bool active_this_present{};
    bool force_reset{};
    /// The generator whose OutputImage GenerateInto copies (this present's).
    std::shared_ptr<SinkFsr3Fi> current;
    // The frame of the last Generate (a change resets the generator's history).
    u32 last_width{};
    u32 last_height{};
    VkFormat last_format{VK_FORMAT_UNDEFINED};
    PixelRect last_picture{};
    std::chrono::steady_clock::time_point last_generate{};
    // Pacing: the smoothed interval between real hand-overs.
    std::chrono::steady_clock::time_point last_hand_over{};
    f64 smoothed_interval_ms{};
    u32 interval_samples{};
    // The HUD-less picture (nvn_fg_hudless.comp).
    std::shared_ptr<HudPass> hud_pass;      ///< also held by every flight that used it
    std::shared_ptr<HudImages> hud_images;  ///< ditto; replaced when the frame changes
    bool hud_failed{};
    bool hud_pq_warned{};
    bool hud_format_warned{};
    /// Presents a HUD-less picture is still given for after the last present with a HUD layer
    /// (the generator resets its history when the HUD-less picture comes or goes).
    u32 hud_hold{};
    /// EDEN_NVN_FG_DEBUG=hudmask: masked pixels tinted red, and the HUD-less picture copied into
    /// the real frame after Generate.
    const bool hud_debug;
    struct Stats {
        u64 presents{};       ///< presents with generation on
        u64 made{};           ///< Generate made a frame
        u64 shown_made{};
        u64 shown_real{};
        u64 acquire_failed{}; ///< a made frame without an extra frame to show it in
        f64 window_interval_ms{};
        u64 window_intervals{};
        u64 window_hud_layer{}; ///< presents of the window with a HUD layer drawn in them
        u64 window_hudless{};   ///< ... given a HUD-less picture
    } stats;
};

} // namespace Vulkan::Nvn
