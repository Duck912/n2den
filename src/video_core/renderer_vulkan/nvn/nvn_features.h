// SPDX-FileCopyrightText: Copyright 2026 n2den Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/settings_enums.h"

namespace Vulkan::Nvn {

/// Whether the NVN HLE graphics path applies `type` when the frame generation setting is on. No
/// type is offered yet. AMD FSR 3.1 frame interpolation exists on the replay's own command buffers
/// (nvn_fsr3_fi.h, PresentFrameGen) but is a developer switch (Settings::NvnFrameGenFsr3,
/// EDEN_NVN_FRAME_GEN=1) until its made frames are good enough; Lossless Scaling records into the
/// emulated GPU's scheduler, not into the replay's command buffer; there is no DLSS frame
/// generation.
[[nodiscard]] constexpr bool FrameGenTypeSupported(Settings::FrameGenType type) {
    static_cast<void>(type);
    return false;
}

/// Whether the presented frame image needs a storage view: DLAA writes it from a compute shader.
/// Frame generation does not: the generator samples the frame and the made frame is copied into
/// its frame by a transfer (the frame generation arguments are kept for the callers).
[[nodiscard]] constexpr bool PresentFrameNeedsStorage(bool dlaa, bool frame_gen_enabled,
                                                      Settings::FrameGenType type) {
    static_cast<void>(frame_gen_enabled);
    static_cast<void>(type);
    return dlaa;
}

} // namespace Vulkan::Nvn
