// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <string>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"

namespace Shader::Backend::SPIRV {

constexpr u32 NUM_TEXTURE_SCALING_WORDS = 4;
constexpr u32 NUM_IMAGE_SCALING_WORDS = 2;
constexpr u32 NUM_TEXTURE_AND_IMAGE_SCALING_WORDS =
    NUM_TEXTURE_SCALING_WORDS + NUM_IMAGE_SCALING_WORDS;

struct RescalingLayout {
    alignas(16) std::array<u32, NUM_TEXTURE_SCALING_WORDS> rescaling_textures;
    alignas(16) std::array<u32, NUM_IMAGE_SCALING_WORDS> rescaling_images;
    u32 down_factor;
};
struct RenderAreaLayout {
    std::array<f32, 4> render_area;
};
constexpr u32 RESCALING_LAYOUT_WORDS_OFFSET = offsetof(RescalingLayout, rescaling_textures);
constexpr u32 RESCALING_LAYOUT_DOWN_FACTOR_OFFSET = offsetof(RescalingLayout, down_factor);
constexpr u32 RENDERAREA_LAYOUT_OFFSET = offsetof(RenderAreaLayout, render_area);
/// Pointer table span ranges (StorageBufferDescriptor::span_slot), pushed for each draw after
/// the rescaling and render area words: per range the 64-bit GPU base (low, high), the size in
/// bytes and an unused word. A size of zero matches no address.
struct TableSpanLayout {
    std::array<std::array<u32, 4>, MAX_TABLE_SPANS> spans;
};
constexpr u32 TABLE_SPAN_LAYOUT_OFFSET =
    static_cast<u32>(sizeof(RescalingLayout) + sizeof(RenderAreaLayout));
static_assert(TABLE_SPAN_LAYOUT_OFFSET % 16 == 0);

[[nodiscard]] std::vector<u32> EmitSPIRV(const Profile& profile, const RuntimeInfo& runtime_info, IR::Program& program, Bindings& bindings);
[[nodiscard]] inline std::vector<u32> EmitSPIRV(const Profile& profile, IR::Program& program) {
    Bindings binding;
    return EmitSPIRV(profile, {}, program, binding);
}

/// EDEN_NX2_NVN_HMMA_DIRECT (cooperative half-matrix multiplies straight from registers) uses NVIDIA's
/// element order: the pipeline cache tells the emitter the device's vendor, and the path is used only on
/// NVIDIA (0x10DE). Call before translating.
void SetHmmaDirectVendor(u32 vendor_id);
/// The direct-HMMA settings in effect, for the translation key ("" when off).
[[nodiscard]] std::string HmmaTranslationKey();

} // namespace Shader::Backend::SPIRV
