// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 n2den Contributors
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

// Descriptor resolution of the draw path: handle words -> textures/samplers, buffer bindings,
// the driver/handle constant banks, and pushing/allocating the descriptor set.

#include <unordered_set>
#include <filesystem>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#include <fmt/format.h>

#include "common/cityhash.h"
#include "common/logging.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "video_core/buffer_cache/raw_coverage.h"
#include "video_core/nvn/state_layouts.h"
#include "video_core/nvn/prerec_probe.h"
#include "video_core/nvn/shader/nvn_handle_program.h"
#include "video_core/renderer_vulkan/nvn/nvn_draw.h"
#include "video_core/renderer_vulkan/nvn/nvn_draw_plan.h"
#include "video_core/renderer_vulkan/nvn/nvn_mirror_raw_stats.h"
#include "video_core/renderer_vulkan/nvn/nvn_replay_phases.h"
#include "video_core/renderer_vulkan/nvn/nvn_sampler_aniso.h"
#include "video_core/renderer_vulkan/nvn/nvn_texture_pool.h"
#include "video_core/surface.h"

namespace Vulkan::Nvn {
namespace {

// EDEN_NX2_NVN_FEEDBACK_STATS=1 (diagnostic): every 600 presents, the feedback copies of the window by shape: the
// sampled target's size and format, colour or depth, the colour slots it is bound to with their channel masks for that
// draw (0 = the draw does not write the target), and whether the sampled level/layer is the one rendered to.
struct FeedbackStats {
    std::unordered_map<std::string, u64> events;
    u64 draws_with_feedback{};
    u64 sources{};
    u64 last_report{};
};
bool FeedbackStatsOn() {
    static const bool on = [] {
        const char* v = std::getenv("EDEN_NX2_NVN_FEEDBACK_STATS");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
FeedbackStats& FeedbackStatsData() {
    static FeedbackStats stats;
    return stats;
}
bool FeedbackStatsMaybeReport(u64 presents) {
    FeedbackStats& st = FeedbackStatsData();
    if (presents < st.last_report + 600) {
        return false;
    }
    const u64 frames = presents - st.last_report;
    st.last_report = presents;
    std::vector<std::pair<u64, std::string>> rows;
    for (const auto& [k, v] : st.events) {
        rows.emplace_back(v, k);
    }
    std::sort(rows.rbegin(), rows.rend());
    LOG_INFO(Render_Vulkan, "[nvn] feedback stats ({} presents): {:.1f} draws/present with feedback, {:.1f} sources/present",
             frames, static_cast<double>(st.draws_with_feedback) / frames, static_cast<double>(st.sources) / frames);
    for (size_t i = 0; i < rows.size() && i < 14; ++i) {
        LOG_INFO(Render_Vulkan, "[nvn] feedback stats  {:8.1f}/present  {}", static_cast<double>(rows[i].first) / frames,
                 rows[i].second);
    }
    st.events.clear();
    st.draws_with_feedback = 0;
    st.sources = 0;
    return true;
}

constexpr u64 MAX_UNIFORM_RANGE = 65536;
constexpr u64 ZERO_SIZE_RANGE_MAX = u64{8} << 20; // longest range of a size-0 storage entry

enum class TargetKind { Dim1D, Dim2D, Dim3D, Dim1DArray, Dim2DArray, Cube, CubeArray, Buffer, Rect };

Shader::TextureType TypeOfTarget(s32 target) {
    switch (static_cast<TexTarget>(target)) {
    case TexTarget::Dim1D:
        return Shader::TextureType::Color1D;
    case TexTarget::Dim3D:
        return Shader::TextureType::Color3D;
    case TexTarget::Dim1DArray:
        return Shader::TextureType::ColorArray1D;
    case TexTarget::Dim2DArray:
    case TexTarget::Dim2DMultisampleArray:
        return Shader::TextureType::ColorArray2D;
    case TexTarget::Rectangle:
        return Shader::TextureType::Color2DRect;
    case TexTarget::Cubemap:
        return Shader::TextureType::ColorCube;
    case TexTarget::CubemapArray:
        return Shader::TextureType::ColorArrayCube;
    case TexTarget::Buffer:
        return Shader::TextureType::Buffer;
    default:
        return Shader::TextureType::Color2D;
    }
}

Shader::TexturePixelFormat ShaderFormatOf(VideoCore::Surface::PixelFormat format) {
    using PF = VideoCore::Surface::PixelFormat;
    using SF = Shader::TexturePixelFormat;
    switch (format) {
    case PF::A8B8G8R8_SNORM:
        return SF::A8B8G8R8_SNORM;
    case PF::A8B8G8R8_SINT:
        return SF::A8B8G8R8_SINT;
    case PF::A8B8G8R8_UINT:
        return SF::A8B8G8R8_UINT;
    case PF::R5G6B5_UNORM:
        return SF::R5G6B5_UNORM;
    case PF::B5G6R5_UNORM:
        return SF::B5G6R5_UNORM;
    case PF::A2B10G10R10_UNORM:
        return SF::A2B10G10R10_UNORM;
    case PF::A2B10G10R10_UINT:
        return SF::A2B10G10R10_UINT;
    case PF::R8_UNORM:
        return SF::R8_UNORM;
    case PF::R8_SNORM:
        return SF::R8_SNORM;
    case PF::R8_SINT:
        return SF::R8_SINT;
    case PF::R8_UINT:
        return SF::R8_UINT;
    case PF::R16G16B16A16_FLOAT:
        return SF::R16G16B16A16_FLOAT;
    case PF::R16G16B16A16_UNORM:
        return SF::R16G16B16A16_UNORM;
    case PF::R16G16B16A16_SNORM:
        return SF::R16G16B16A16_SNORM;
    case PF::R16G16B16A16_SINT:
        return SF::R16G16B16A16_SINT;
    case PF::R16G16B16A16_UINT:
        return SF::R16G16B16A16_UINT;
    case PF::B10G11R11_FLOAT:
        return SF::B10G11R11_FLOAT;
    case PF::R32G32B32A32_UINT:
        return SF::R32G32B32A32_UINT;
    case PF::R32G32B32A32_FLOAT:
        return SF::R32G32B32A32_FLOAT;
    case PF::R32G32B32A32_SINT:
        return SF::R32G32B32A32_SINT;
    case PF::R32G32_FLOAT:
        return SF::R32G32_FLOAT;
    case PF::R32G32_SINT:
        return SF::R32G32_SINT;
    case PF::B8G8R8A8_UNORM:
        return SF::B8G8R8A8_UNORM;
    default:
        return SF::A8B8G8R8_UNORM;
    }
}

u32 PackSwizzle(const std::array<VkComponentSwizzle, 4>& s) {
    return static_cast<u32>(s[0]) | static_cast<u32>(s[1]) << 4 | static_cast<u32>(s[2]) << 8 |
           static_cast<u32>(s[3]) << 12;
}

/// NVNtextureSwizzle (ZERO 0, ONE 1, R 2, G 3, B 4, A 5) of a 3-bit-packed word component.
VkComponentSwizzle FromNvn(u32 value) {
    switch (value) {
    case 0:
        return VK_COMPONENT_SWIZZLE_ZERO;
    case 1:
        return VK_COMPONENT_SWIZZLE_ONE;
    case 2:
        return VK_COMPONENT_SWIZZLE_R;
    case 3:
        return VK_COMPONENT_SWIZZLE_G;
    case 4:
        return VK_COMPONENT_SWIZZLE_B;
    default:
        return VK_COMPONENT_SWIZZLE_A;
    }
}

/// Component k of a swizzle result, as the source channel it reads (R..A) or ZERO/ONE.
VkComponentSwizzle Compose(VkComponentSwizzle outer, const std::array<VkComponentSwizzle, 4>& inner) {
    switch (outer) {
    case VK_COMPONENT_SWIZZLE_R:
        return inner[0];
    case VK_COMPONENT_SWIZZLE_G:
        return inner[1];
    case VK_COMPONENT_SWIZZLE_B:
        return inner[2];
    case VK_COMPONENT_SWIZZLE_A:
        return inner[3];
    default:
        return outer;
    }
}

std::array<VkComponentSwizzle, 4> TextureSwizzle(const Texture& texture) {
    std::array<VkComponentSwizzle, 4> result{VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                                             VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A};
    const VC::TextureDesc& d = texture.desc;
    if (d.set_swizzle) {
        for (u32 c = 0; c < 4; ++c) {
            result[c] = FromNvn((d.swizzle >> (3 * c)) & 7);
        }
    }
    if (d.view.set_swizzle) {
        const auto inner = result;
        for (u32 c = 0; c < 4; ++c) {
            result[c] = Compose(FromNvn(d.view.swizzle[c]), inner);
        }
    }
    return result;
}

VkImageViewType DummyViewType(Shader::TextureType type) {
    switch (type) {
    case Shader::TextureType::Color1D:
        return VK_IMAGE_VIEW_TYPE_1D;
    case Shader::TextureType::ColorArray1D:
        return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case Shader::TextureType::Color3D:
        return VK_IMAGE_VIEW_TYPE_3D;
    case Shader::TextureType::ColorCube:
        return VK_IMAGE_VIEW_TYPE_CUBE;
    case Shader::TextureType::ColorArrayCube:
        return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    case Shader::TextureType::ColorArray2D:
        return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    default:
        return VK_IMAGE_VIEW_TYPE_2D;
    }
}

} // namespace

const std::shared_ptr<Texture>& DrawContext::TextureOfId(u32 id) const {
    static const std::shared_ptr<Texture> none;
    if (!submission || id == 0 || id >= submission->texture_pool_snapshot.size()) {
        return none;
    }
    const u64 serial = submission->texture_pool_snapshot[id];
    if (serial == 0) {
        return none;
    }
    TextureSlot& slot = texture_slots[id % texture_slots.size()];
    if (slot.id == id && slot.serial == serial && slot.epoch == impl.texture_epoch) {
        return *slot.texture;
    }
    const auto it = impl.textures.find(serial);
    if (it == impl.textures.end()) {
        return none;
    }
    // unordered_map nodes keep their address until erased (which bumps texture_epoch).
    slot = {id, serial, impl.texture_epoch, &it->second};
    return it->second;
}

u64 DrawContext::SamplerSerialOfId(u32 id) const {
    if (!submission || id >= submission->sampler_pool_snapshot.size()) {
        return 0;
    }
    return submission->sampler_pool_snapshot[id];
}

VkSampler DrawContext::SamplerOf(u32 id, u64 serial, bool boosted) {
    SamplerSlot& slot = sampler_slots[id % sampler_slots.size()];
    if (slot.id != id || slot.serial != serial || slot.epoch != resources.samplers_epoch) {
        slot = {id, serial, resources.samplers_epoch, VK_NULL_HANDLE, VK_NULL_HANDLE};
    }
    VkSampler& cached = boosted ? slot.boosted : slot.plain;
    if (cached != VK_NULL_HANDLE) {
        return cached;
    }
    const VkSampler sampler = resources.GetSampler(serial, boosted);
    if (sampler != *resources.fallback_sampler) {
        cached = sampler;
    }
    return sampler;
}

BufferRef DrawContext::PushConstantBankRef(size_t block) {
    // One arena copy per submission and push: every draw until the next push shares it.
    BankCache& cache = push_banks[block];
    const u64 seq = host->HostFlight().seq;
    if (cache.seq != seq || cache.a != push_gen[block]) {
        static_assert(PUSH_CONSTANT_BLOCK_SIZE == VC::PushConstantBankSize);
        u8* pointer = nullptr;
        cache.ref = AllocArena(VC::PushConstantBankSize, 256, &pointer);
        std::memcpy(pointer, push_constants[block].data(), VC::PushConstantBankSize);
        cache.seq = seq;
        cache.a = push_gen[block];
    }
    return cache.ref;
}

std::optional<u32> DrawContext::ReadHandleWord(u32 stage, const VC::HandleRef& ref,
                                               VC::HandleWordKind kind) const {
    if (stage >= BIND_STAGES) {
        return std::nullopt;
    }
    const StageBindings& bindings = stages[stage];
    switch (ref.source) {
    case VC::HandleSource::Combined:
        if (ref.slot < bindings.combined.size()) {
            return static_cast<u32>(bindings.combined[ref.slot]);
        }
        return std::nullopt;
    case VC::HandleSource::SeparateTexture:
        if (ref.slot < bindings.separate_texture.size()) {
            return static_cast<u32>(bindings.separate_texture[ref.slot]);
        }
        return std::nullopt;
    case VC::HandleSource::SeparateSampler:
        if (ref.slot < bindings.separate_sampler.size()) {
            return static_cast<u32>(bindings.separate_sampler[ref.slot]);
        }
        return std::nullopt;
    case VC::HandleSource::Image:
        if (ref.slot < bindings.image.size()) {
            return static_cast<u32>(bindings.image[ref.slot]);
        }
        return std::nullopt;
    case VC::HandleSource::UniformBuffer: {
        // The game stored ids of the pools it bound (nvnDeviceGetTextureHandle); the hardware
        // indexes the bound pool with them, the replay's tables hold every pool.
        const std::optional<u32> word = ReadUniformWord(stage, ref.slot, ref.byte_offset);
        if (!word) {
            return std::nullopt;
        }
        return static_cast<u32>(
            VC::RebaseHandleWord(*word, kind, texture_pool_base, sampler_pool_base));
    }
    case VC::HandleSource::None:
        return 0u;
    case VC::HandleSource::ComputeTexture:
        if (ref.slot < stages[STAGE_COMPUTE].combined.size()) {
            return static_cast<u32>(stages[STAGE_COMPUTE].combined[ref.slot]);
        }
        return std::nullopt;
    case VC::HandleSource::ComputeImage:
        if (ref.slot < stages[STAGE_COMPUTE].image.size()) {
            return static_cast<u32>(stages[STAGE_COMPUTE].image[ref.slot]);
        }
        return std::nullopt;
    case VC::HandleSource::ComputeSeparateTexture:
        if (ref.slot < stages[STAGE_COMPUTE].separate_texture.size()) {
            return static_cast<u32>(stages[STAGE_COMPUTE].separate_texture[ref.slot]);
        }
        return std::nullopt;
    case VC::HandleSource::ComputeSeparateSampler:
        if (ref.slot < stages[STAGE_COMPUTE].separate_sampler.size()) {
            return static_cast<u32>(stages[STAGE_COMPUTE].separate_sampler[ref.slot]);
        }
        return std::nullopt;
    default:
        return std::nullopt;
    }
}

BufferBinding DrawContext::ResolveStorageBinding(const VC::DescriptorBinding& binding,
                                                 u32 element) const {
    const u32 stage = static_cast<u32>(binding.stage);
    const u32 slot = binding.slot + element;
    switch (binding.storage_source) {
    case VC::StorageSource::DriverTable:
        if (stage < BIND_STAGES && slot < stages[stage].storage.size()) {
            return stages[stage].storage[slot];
        }
        break;
    case VC::StorageSource::ComputeStorageEntry:
        if (slot < stages[STAGE_COMPUTE].storage.size()) {
            return stages[STAGE_COMPUTE].storage[slot];
        }
        break;
    case VC::StorageSource::ComputeUniformEntry:
        if (slot < stages[STAGE_COMPUTE].uniform.size()) {
            return stages[STAGE_COMPUTE].uniform[slot];
        }
        break;
    case VC::StorageSource::UniformBufferWord: {
        const u32 offset = binding.storage_offset + element * VC::StorageBufferStride;
        const auto lo = ReadUniformWord(stage, binding.slot, offset);
        const auto hi = ReadUniformWord(stage, binding.slot, offset + 4);
        const auto size = ReadUniformWord(stage, binding.slot, offset + 8);
        if (lo && hi && size) {
            return {static_cast<u64>(*lo) | static_cast<u64>(*hi) << 32, *size};
        }
        break;
    }
    default:
        break;
    }
    return {};
}

std::optional<u32> DrawContext::ReadBindingHandleWord(const VC::DescriptorLayout& layout,
                                                      const VC::DescriptorBinding& binding,
                                                      const VC::HandleRef& ref,
                                                      VC::HandleWordKind kind) const {
    const u32 stage = static_cast<u32>(binding.stage);
    if (ref.source != VC::HandleSource::Program) {
        return ReadHandleWord(stage, ref, kind);
    }
    // The shader reads the handle from a table in memory (a storage buffer the game bound): the
    // hardware runs that load for each fragment, the replay evaluates it once for the draw from
    // the same words. A word the game stored holds ids of the pools it bound, like a word read
    // from a uniform buffer.
    VC::GuestMemory* const memory = impl.guest.load(std::memory_order_acquire);
    // With a draw log in a selected frame, each evaluation is logged with the words it read.
    const bool hp_trace = dbg.selected && dbg.draw_log != 0;
    std::string hp_log;
    const auto word = VC::EvaluateHandleProgram(
        binding.handle_program, impl.device.GetStorageBufferAlignment(),
        [&](u32 bank, u32 offset) -> u32 {
            u32 v = 0;
            if (bank >= VC::FirstUniformBank) {
                v = ReadUniformWord(stage, bank - VC::FirstUniformBank, offset).value_or(0);
            } else if (bank == VC::HandleBank) {
                // A word of the handle bank: what the game bound with bindTexture / bindSampler
                // (Kirby Air Riders' programs OR the separate texture and sampler words,
                // c2[0x168] | c2[0x568]). The bound words are kept in global ids; the program's
                // result is rebased below, so the word goes back to the bound pools' ids first.
                const VC::HandleClassification classified =
                    VC::ClassifyHandleWord(bank, offset, VC::HandleWant::Texture);
                if (classified.source != VC::HandleSource::Unsupported) {
                    const VC::HandleRef ref{classified.source, classified.slot, bank, offset};
                    const u32 global = ReadHandleWord(stage, ref).value_or(0);
                    u32 texture_id = global & 0xFFFFF;
                    u32 sampler_id = global >> 20;
                    if (texture_id != 0) {
                        texture_id -= texture_pool_base;
                    }
                    if (sampler_id != 0) {
                        sampler_id -= sampler_pool_base;
                    }
                    v = texture_id | sampler_id << 20;
                }
            } else if (bank == VC::DriverBank && stage == STAGE_COMPUTE &&
                       building_compute_layout != nullptr) {
                // A compute program's handle table is inside its driver bank (c0): the word the
                // dispatch fills there (FillComputeBank) from what the game bound, read as the
                // handle bank's words are (Kirby Air Riders' per-model light bake reads
                // c0[0x20] | c0[0x28] and c0[0xe0] | c0[0xf8]; read as 0, it sampled nothing).
                const VC::ComputeHandleTables tables = building_compute_layout->HandleTables();
                const VC::HandleClassification classified =
                    VC::ClassifyHandleWord(bank, offset, VC::HandleWant::Texture, &tables);
                if (classified.source != VC::HandleSource::Unsupported) {
                    const VC::HandleRef ref{classified.source, classified.slot, bank, offset};
                    const u32 global = ReadHandleWord(stage, ref).value_or(0);
                    u32 texture_id = global & 0xFFFFF;
                    u32 sampler_id = global >> 20;
                    if (texture_id != 0) {
                        texture_id -= texture_pool_base;
                    }
                    if (sampler_id != 0) {
                        sampler_id -= sampler_pool_base;
                    }
                    v = texture_id | sampler_id << 20;
                    if (hp_trace) {
                        const StageBindings& cb = stages[STAGE_COMPUTE];
                        const auto at = [](const auto& a, u32 i) -> u64 { return i < a.size() ? static_cast<u64>(a[i]) : ~u64{0}; };
                        const VC::ComputeDriverLayout& cl = *building_compute_layout;
                        hp_log += fmt::format(" (layout tex {:#x}+{} img {:#x}+{} total {:#x}/{:#x})",
                                              cl.texture_offset, cl.texture_count, cl.image_offset,
                                              cl.image_count, cl.end_offset, cl.declared_total);
                        hp_log += fmt::format(" (c0 src {} slot {} global {:#x}; tex {:#x} img {:#x} septex {:#x} sepsmp {:#x})",
                                              static_cast<int>(classified.source), classified.slot, global,
                                              at(cb.combined, classified.slot), at(cb.image, classified.slot),
                                              at(cb.separate_texture, classified.slot), at(cb.separate_sampler, classified.slot));
                    }
                } else if (hp_trace) {
                    hp_log += fmt::format(" (c0 unclassified: {})", classified.reason);
                }
            }
            if (hp_trace) hp_log += fmt::format(" c{}[{:#x}]={:#x}", bank, offset, v);
            return v;
        },
        [&](u32 index) -> VC::HandleProgramBuffer {
            for (const VC::DescriptorBinding& storage : layout.bindings) {
                if (storage.role == VC::DescriptorRole::StorageBuffer &&
                    storage.stage == binding.stage && storage.storage_index == index) {
                    const BufferBinding resolved = ResolveStorageBinding(storage, 0);
                    if (hp_trace) hp_log += fmt::format(" ssbo{}={:#x}/{:#x}", index, resolved.address, resolved.size);
                    return {resolved.address, resolved.size};
                }
            }
            if (hp_trace) hp_log += fmt::format(" ssbo{}=none", index);
            return {};
        },
        [&](u64 address) -> std::optional<u32> {
            u32 value = 0;
            VC::PreRec::NoteRead(VC::PreRec::Cls::HandleMem, address, sizeof(value));
            const bool ok = memory != nullptr && memory->Read(address, &value, sizeof(value));
            if (hp_trace) hp_log += fmt::format(" m[{:#x}]={}", address, ok ? fmt::format("{:#x}", value) : std::string{"unreadable"});
            if (VC::PreRec::Detail::ra_ahead) [[unlikely]] {
                impl.RaNoteHandleWord(address, ok ? value : 0, ok);
            }
            if (!ok) {
                return std::nullopt;
            }
            return value;
        });
    if (hp_trace) {
        std::string code;
        for (const u32 w : binding.handle_program) code += fmt::format("{:x} ", w);
        LOG_INFO(Render_Vulkan, "[hp] f{} #{} stage{} prog=[{}] reads:{} -> {}", dbg.frame, dbg.draw_index,
                 stage, code, hp_log, word ? fmt::format("{:#x}", *word) : std::string{"none"});
    }
    if (!word) {
        return std::nullopt;
    }
    return static_cast<u32>(
        VC::RebaseHandleWord(*word, kind, texture_pool_base, sampler_pool_base));
}

namespace {

/// A texture buffer: texels in a range of a memory pool, no image (so no storage), and a shader
/// that fetches from it must be translated for a buffer, not for a 1D image.
bool IsTextureBuffer(const Texture& texture) {
    return texture.desc.target == static_cast<s32>(TexTarget::Buffer) &&
           texture.host.format != VK_FORMAT_UNDEFINED;
}

/// What the shader translation needs to know about the texture behind a handle.
TextureInfo InfoOfTexture(const Texture& texture) {
    const s32 target = texture.desc.view.set_target ? texture.desc.view.target : texture.desc.target;
    TextureInfo info;
    info.type = TypeOfTarget(target);
    info.format = ShaderFormatOf(texture.host.pixel_format);
    info.is_integer = VideoCore::Surface::IsPixelFormatInteger(texture.host.pixel_format);
    return info;
}

/// Longest uniform buffer range a frozen oracle keeps (the NVN limit is 64 KiB).
constexpr u64 FROZEN_UNIFORM_BYTES = 65536;
constexpr u64 FROZEN_CHUNK = 4096;

/// A copy of the state QueryTexture reads (see DrawContext::FreezeOracle).
class FrozenOracle final : public TextureOracle {
public:
    struct Uniform {
        std::vector<u8> bytes;          ///< the bound range (inline updates applied)
        std::vector<u8> readable;       ///< per FROZEN_CHUNK: guest memory could be read
    };
    struct Stage {
        std::array<u32, 64> combined{};
        std::array<u32, 128> separate_texture{};
        std::array<u32, 32> image{};
        std::array<Uniform, 32> uniform;
    };

    [[nodiscard]] TextureInfo Query(u32 stage, const VC::NvnHandleRecord& record) const override {
        VC::HandleClassification classified = VC::ClassifyHandleWord(
            record.bank, record.offset, VC::HandleWant::Texture, compute ? &*compute : nullptr);
        if (classified.source == VC::HandleSource::Unsupported && compute) {
            classified = VC::ClassifyHandleWord(record.bank, record.offset, VC::HandleWant::Image,
                                                &*compute);
        }
        if (classified.source == VC::HandleSource::Unsupported) {
            return {};
        }
        const std::optional<u32> word = ReadWord(stage, classified.source, classified.slot,
                                                 record.offset);
        if (!word) {
            return {};
        }
        const auto it = textures.find(VC::TextureIdOf(*word));
        return it == textures.end() ? TextureInfo{} : it->second;
    }

    std::array<Stage, BIND_STAGES> stages;
    u32 texture_pool_base{};
    u32 sampler_pool_base{};
    std::optional<VC::ComputeHandleTables> compute;
    /// Texture id -> facts of the texture it names; ids without an entry have no texture.
    std::unordered_map<u32, TextureInfo> textures;

private:
    [[nodiscard]] std::optional<u32> ReadWord(u32 stage, VC::HandleSource source, u32 slot,
                                              u32 offset) const {
        if (stage >= BIND_STAGES) {
            return std::nullopt;
        }
        const Stage& bound = stages[stage];
        switch (source) {
        case VC::HandleSource::Combined:
            return slot < bound.combined.size() ? std::optional<u32>{bound.combined[slot]}
                                                : std::nullopt;
        case VC::HandleSource::SeparateTexture:
            return slot < bound.separate_texture.size()
                       ? std::optional<u32>{bound.separate_texture[slot]}
                       : std::nullopt;
        case VC::HandleSource::SeparateSampler:
            // A sampler word holds no texture id (sampler id << 20): no texture.
            return 0u;
        case VC::HandleSource::Image:
            return slot < bound.image.size() ? std::optional<u32>{bound.image[slot]}
                                             : std::nullopt;
        case VC::HandleSource::UniformBuffer: {
            if (slot >= bound.uniform.size()) {
                return std::nullopt;
            }
            const Uniform& uniform = bound.uniform[slot];
            if (u64{offset} + sizeof(u32) > uniform.bytes.size()) {
                return std::nullopt;
            }
            for (u64 at = offset / FROZEN_CHUNK; at <= (offset + sizeof(u32) - 1) / FROZEN_CHUNK;
                 ++at) {
                if (!uniform.readable[at]) {
                    return std::nullopt;
                }
            }
            u32 value;
            std::memcpy(&value, uniform.bytes.data() + offset, sizeof(value));
            return static_cast<u32>(VC::RebaseHandleWord(value, VC::HandleWordKind::Texture,
                                                         texture_pool_base, sampler_pool_base));
        }
        case VC::HandleSource::None:
            return 0u;
        case VC::HandleSource::ComputeTexture:
            return slot < stages[STAGE_COMPUTE].combined.size()
                       ? std::optional<u32>{stages[STAGE_COMPUTE].combined[slot]}
                       : std::nullopt;
        case VC::HandleSource::ComputeImage:
            return slot < stages[STAGE_COMPUTE].image.size()
                       ? std::optional<u32>{stages[STAGE_COMPUTE].image[slot]}
                       : std::nullopt;
        case VC::HandleSource::ComputeSeparateTexture:
            return slot < stages[STAGE_COMPUTE].separate_texture.size()
                       ? std::optional<u32>{stages[STAGE_COMPUTE].separate_texture[slot]}
                       : std::nullopt;
        case VC::HandleSource::ComputeSeparateSampler:
            return std::nullopt; // a sampler word names no texture
        default:
            return std::nullopt;
        }
    }
};

} // namespace

std::unique_ptr<TextureOracle> DrawContext::FreezeOracle(
    u32 stage_mask, const VC::ComputeHandleTables* compute) const {
    auto frozen = std::make_unique<FrozenOracle>();
    frozen->texture_pool_base = texture_pool_base;
    frozen->sampler_pool_base = sampler_pool_base;
    if (compute != nullptr) {
        frozen->compute = *compute;
    }
    VC::GuestMemory* memory = impl.guest.load(std::memory_order_acquire);
    // Texture ids that can come out of the copied words, resolved to their facts now.
    const auto note_word = [&](u32 word) {
        const u32 id = VC::TextureIdOf(word);
        if (id == 0 || frozen->textures.contains(id)) {
            return;
        }
        const std::shared_ptr<Texture> texture = TextureOfId(id);
        if (texture && (texture->storage || IsTextureBuffer(*texture))) {
            frozen->textures.emplace(id, InfoOfTexture(*texture));
        }
    };
    for (u32 stage = 0; stage < BIND_STAGES; ++stage) {
        if ((stage_mask & (1u << stage)) == 0) {
            continue;
        }
        const StageBindings& bound = stages[stage];
        FrozenOracle::Stage& out = frozen->stages[stage];
        for (size_t i = 0; i < out.combined.size(); ++i) {
            out.combined[i] = static_cast<u32>(bound.combined[i]);
            note_word(out.combined[i]);
        }
        for (size_t i = 0; i < out.separate_texture.size(); ++i) {
            out.separate_texture[i] = static_cast<u32>(bound.separate_texture[i]);
            note_word(out.separate_texture[i]);
        }
        for (size_t i = 0; i < out.image.size(); ++i) {
            out.image[i] = static_cast<u32>(bound.image[i]);
            note_word(out.image[i]);
        }
        for (size_t slot = 0; slot < out.uniform.size(); ++slot) {
            const BufferBinding& binding = bound.uniform[slot];
            FrozenOracle::Uniform& uniform = out.uniform[slot];
            const u64 size = (std::min)(binding.size, FROZEN_UNIFORM_BYTES);
            if (binding.address == 0 || size < sizeof(u32) || memory == nullptr) {
                continue;
            }
            uniform.bytes.resize(size);
            uniform.readable.assign((size + FROZEN_CHUNK - 1) / FROZEN_CHUNK, 0);
            VC::PreRec::NoteRead(VC::PreRec::Cls::OracleUniform, binding.address, size);
            if (ReadSnapshotBytes(binding.address, uniform.bytes.data(), size) ||
                memory->Read(binding.address, uniform.bytes.data(), size)) {
                std::fill(uniform.readable.begin(), uniform.readable.end(), u8{1});
            } else {
                for (u64 chunk = 0; chunk < uniform.readable.size(); ++chunk) {
                    const u64 begin = chunk * FROZEN_CHUNK;
                    const u64 length = (std::min)(FROZEN_CHUNK, size - begin);
                    uniform.readable[chunk] =
                        memory->Read(binding.address + begin, uniform.bytes.data() + begin, length)
                            ? 1
                            : 0;
                }
            }
            // Inline updates of this submission are newer than guest memory; the last one wins.
            for (const InlineUpdate& update : inline_updates) {
                const u64 lo = (std::max)(update.address, binding.address);
                const u64 hi = (std::min)(update.address + update.size, binding.address + size);
                if (lo < hi) {
                    std::memcpy(uniform.bytes.data() + (lo - binding.address),
                                update.data + (lo - update.address), hi - lo);
                    for (u64 chunk = (lo - binding.address) / FROZEN_CHUNK;
                         chunk <= (hi - 1 - binding.address) / FROZEN_CHUNK; ++chunk) {
                        uniform.readable[chunk] = 1;
                    }
                }
            }
            for (u64 at = 0; at + sizeof(u32) <= size; at += sizeof(u32)) {
                u32 word;
                std::memcpy(&word, uniform.bytes.data() + at, sizeof(word));
                note_word(static_cast<u32>(VC::RebaseHandleWord(
                    word, VC::HandleWordKind::Texture, texture_pool_base, sampler_pool_base)));
            }
        }
    }
    return frozen;
}

TextureInfo DrawContext::QueryTexture(u32 stage, const VC::NvnHandleRecord& record,
                                      const VC::ComputeHandleTables* compute) const {
    VC::HandleClassification classified =
        VC::ClassifyHandleWord(record.bank, record.offset, VC::HandleWant::Texture, compute);
    if (classified.source == VC::HandleSource::Unsupported && compute != nullptr) {
        // A compute shader's image handle words sit in the image table of its driver bank.
        classified = VC::ClassifyHandleWord(record.bank, record.offset, VC::HandleWant::Image,
                                            compute);
    }
    if (classified.source == VC::HandleSource::Unsupported) {
        return {};
    }
    const VC::HandleRef ref{classified.source, classified.slot, record.bank, record.offset};
    const std::optional<u32> word = ReadHandleWord(stage, ref);
    if (!word) {
        return {};
    }
    const std::shared_ptr<Texture>& texture = TextureOfId(VC::TextureIdOf(*word));
    if (!texture || (!texture->storage && !IsTextureBuffer(*texture))) {
        return {};
    }
    return InfoOfTexture(*texture);
}

// ---------------------------------------------------------------------------------------------

namespace {

/// Fills the c0 driver bank of a graphics stage. `mesh_dims`: the workgroup counts of the last
/// 3D mesh-task draw, which the draw macro leaves in the bank (VC::DriverMeshDimsOffset).
void FillDriverBank(u32 stage, const StageBindings& bindings, std::span<const u8> push_constants,
                    const std::array<u32, 3>& mesh_dims, u8* out) {
    std::memset(out, 0, DRIVER_BANK_SIZE);
    if (stage < VC::ShaderStageCount) {
        const u32 base = VC::StorageBufferBase(static_cast<VC::ShaderStage>(stage));
        for (u32 slot = 0; slot < VC::StorageBufferSlots; ++slot) {
            const BufferBinding& binding = bindings.storage[slot];
            u8* entry = out + base + slot * VC::StorageBufferStride;
            if (base + (slot + 1) * VC::StorageBufferStride > DRIVER_BANK_SIZE) {
                break;
            }
            std::memcpy(entry, &binding.address, sizeof(u64));
            const u32 size = static_cast<u32>((std::min<u64>)(binding.size, 0xFFFFFFFFull));
            std::memcpy(entry + 8, &size, sizeof(u32));
        }
    }
    // Push constants of the graphics block (offset 0x10 of the driver bank).
    std::memcpy(out + 0x10, push_constants.data(),
                (std::min<size_t>)(push_constants.size(), 0x100));
    // Largest point size the shader may write (nxnative: the host writes 2047).
    const float largest_point_size = 2047.0f;
    std::memcpy(out + 0x610, &largest_point_size, sizeof(largest_point_size));
    std::memcpy(out + VC::DriverMeshDimsOffset, mesh_dims.data(), sizeof(mesh_dims));
}

/// Fills the c2 handle tables.
void FillHandleBank(const StageBindings& bindings, u8* out) {
    std::memset(out, 0, VC::HandleBankEnd);
    const auto put = [&](u32 offset, u64 value) {
        const u32 word = static_cast<u32>(value);
        std::memcpy(out + offset, &word, sizeof(word));
    };
    for (u32 slot = 0; slot < VC::CombinedHandleSlots; ++slot) {
        put(VC::CombinedHandleBase + slot * VC::HandleStride, bindings.combined[slot]);
    }
    for (u32 slot = 0; slot < VC::ImageHandleSlots; ++slot) {
        if (bindings.image[slot] != 0) {
            put(VC::ImageHandleBase + slot * VC::HandleStride, bindings.image[slot]);
        }
    }
    for (u32 slot = 0; slot < VC::SeparateTextureSlots; ++slot) {
        put(VC::SeparateTextureBase + slot * VC::HandleStride, bindings.separate_texture[slot]);
        put(VC::SeparateSamplerBase + slot * VC::HandleStride, bindings.separate_sampler[slot]);
    }
}

} // namespace

void DrawContext::NoteFallback(bool graphics, DescReason reason, const std::string& detail) {
    if (Debug::Tracing()) {
        dbg_notes += fmt::format("{}[{}] ", static_cast<u32>(reason), detail);
    }
    const u32 bind = graphics ? 0 : 1;
    const u32 index = static_cast<u32>(reason);
    counters.fallbacks[bind][index].fetch_add(1, std::memory_order_relaxed);
    const u32 bit = 1u << index;
    if ((fallback_logged[bind] & bit) == 0) {
        fallback_logged[bind] |= bit;
        if (DescReasonIsFallback(reason)) {
            LOG_WARNING(Render_Vulkan, "[nvn] descriptor fallback ({}): {}; a dummy is bound",
                        graphics ? "graphics" : "compute", DescReasonName(reason));
        } else {
            // What the hardware itself does with an empty or unsized binding (see
            // DescReasonIsFallback): counted, not a fault.
            LOG_INFO(Render_Vulkan, "[nvn] descriptor ({}): {}", graphics ? "graphics" : "compute",
                     DescReasonName(reason));
        }
    }
}

void DrawContext::LogUnboundStorage(bool graphics, const PipelineBase& pipe,
                                    const VC::DescriptorBinding& binding, u32 slot,
                                    const BufferBinding& resolved) {
    const u32 stage = static_cast<u32>(binding.stage);
    u64 hash = 0;
    if (stage < VC::ShaderStageCount) {
        if (const auto it = resources.program_hashes.find(stages[stage].program_serial);
            it != resources.program_hashes.end()) {
            hash = it->second[stage];
        }
    }
    const u32 source = static_cast<u32>(binding.storage_source);
    // (looked up first: emplace builds a tree node, a heap allocation, before it finds the key)
    const std::tuple<u64, u32, u32, u32> logged_key{hash, stage, source, slot};
    if (unbound_logged.contains(logged_key) || !unbound_logged.insert(logged_key).second) {
        return;
    }
    const StageBindings& bound = stages[stage < BIND_STAGES ? stage : 0];
    std::string storage_slots;
    std::string uniform_slots;
    for (u32 i = 0; i < bound.storage.size(); ++i) {
        if (bound.storage[i].address != 0) {
            storage_slots += fmt::format("{}:{:#x} ", i, bound.storage[i].size);
        }
    }
    for (u32 i = 0; i < bound.uniform.size(); ++i) {
        if (bound.uniform[i].address != 0) {
            uniform_slots += fmt::format("{}:{:#x} ", i, bound.uniform[i].size);
        }
    }
    const VC::ComputeDriverLayout& compute = pipe.compute_layout;
    LOG_INFO(Render_Vulkan,
             "[nvn] storage buffer without a range ({}): program {:016x} stage {} source {} slot {} "
             "(binding {}, {}, entry {:#x}/{:#x}); bound storage slots [{}] uniform slots [{}]; "
             "compute layout uniform {}@{:#x} storage {}@{:#x}",
             graphics ? "graphics" : "compute", hash, stage, source, slot, binding.binding,
             binding.is_written ? "written" : "read", resolved.address, resolved.size,
             storage_slots, uniform_slots, compute.uniform_count, compute.uniform_offset,
             compute.storage_count, compute.storage_offset);
}

bool DrawContext::ViewKeyOf(const Texture& texture, const Storage& s, Shader::TextureType type,
                            bool is_image, ViewKey& key) {
    // Everything below is a function of the texture object, its storage and the binding kind,
    // none of which changes while the texture lives: remember the answer.
    const u32 kind = static_cast<u32>(type) << 1 | (is_image ? 1u : 0u);
    const size_t hash = (reinterpret_cast<uintptr_t>(&texture) >> 4) * 31 + kind;
    ViewSlot& slot = view_slots[hash % view_slots.size()];
    // A smart BC stand-in's storage can change format (Recorder::RefitStandin): it is in the key.
    if (slot.texture == &texture && slot.serial == texture.serial && slot.storage == &s &&
        slot.kind == kind && slot.storage_format == s.host.format) {
        key = slot.key;
        return slot.compatible;
    }
    const u32 level_base = texture.desc.view.set_levels ? texture.desc.view.base_level : 0;
    key = ViewKey{};
    // A BC stand-in is viewed in its storage's BC format (each storage chooses its own), with the
    // texture object's sRGB-ness.
    key.format = s.host.bc_standin ? StandinViewFormat(texture.host, s.host) : texture.host.format;
    if (TracedStorageWidth() != 0 && s.extent.width == TracedStorageWidth()) [[unlikely]] {
        static std::unordered_set<u64> logged;
        if (logged.insert(texture.serial).second) {
            LOG_INFO(Render_Vulkan,
                     "[nvn] trace view tex {:x} {}x{} desc fmt {:#x} storage desc fmt {:#x} "
                     "texture host vk {} storage host vk {} standin {} view vk {} pool {:x}+{:#x}",
                     texture.serial, s.extent.width, s.extent.height, texture.desc.format,
                     s.desc.format, static_cast<int>(texture.host.format),
                     static_cast<int>(s.host.format), s.host.bc_standin,
                     static_cast<int>(key.format), s.pool_serial, s.pool_offset);
        }
    }
    key.aspect = s.aspect;
    if (s.host.depth && s.host.stencil) {
        const bool want_stencil = texture.desc.stencil ||
                                  (texture.desc.view.set_dsmode && texture.desc.view.dsmode == 2);
        key.aspect = want_stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
    }
    key.base_level = (std::min)(level_base, s.levels - 1);
    // A view cannot address zero levels or layers: a count of 0 (SetLevels / SetLayers with no
    // range) is the full range from the base on.
    key.levels = texture.desc.view.set_levels && texture.desc.view.nlevels != 0
                     ? (std::max<u32>)(1u, (std::min<u32>)(texture.desc.view.nlevels,
                                                           s.levels - key.base_level))
                     : s.levels - key.base_level;
    const u32 layer_base = texture.desc.view.set_layers ? texture.desc.view.min_layer : 0;
    // The layers a 2D / 2D_ARRAY view can address: the array layers, or the depth
    // slices of a 3D image (a 3D storage declared as 2D by the shader).
    const bool slices = s.type == VK_IMAGE_TYPE_3D && !is_image &&
                        (s.create_flags & VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT) != 0;
    const u32 total_layers =
        s.type == VK_IMAGE_TYPE_3D ? (std::max)(s.extent.depth >> key.base_level, 1u) : s.layers;
    const u32 layer_total = texture.desc.view.set_layers && texture.desc.view.nlayers != 0
                                ? texture.desc.view.nlayers
                                : total_layers;
    key.base_layer = (std::min)(layer_base, total_layers - 1);
    const u32 layer_count = (std::max)(1u, (std::min)(layer_total, total_layers - key.base_layer));
    // A storage image view must have the identity swizzle (0 = IDENTITY). A BC4/BC5 stand-in holds
    // the decoded (L, L, L, A) as R / RG: its swizzle maps that back under the guest's.
    key.swizzle = is_image ? 0
                           : PackSwizzle(ComposeStandinSwizzle(TextureSwizzle(texture),
                                                               BcStandinOf(s.host)));
    bool compatible = true;
    switch (type) {
    case Shader::TextureType::Color1D:
        key.type = VK_IMAGE_VIEW_TYPE_1D;
        key.layers = 1;
        compatible = s.type == VK_IMAGE_TYPE_1D;
        break;
    case Shader::TextureType::ColorArray1D:
        key.type = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
        key.layers = layer_count;
        compatible = s.type == VK_IMAGE_TYPE_1D;
        break;
    case Shader::TextureType::Color3D:
        key.type = VK_IMAGE_VIEW_TYPE_3D;
        key.layers = 1;
        key.base_layer = 0;
        compatible = s.type == VK_IMAGE_TYPE_3D;
        break;
    case Shader::TextureType::ColorCube:
        key.type = VK_IMAGE_VIEW_TYPE_CUBE;
        key.layers = 6;
        // The sampling instruction picks the dimension: six layers of a cube-compatible 2D array
        // (a point-light atlas) are sampled as a cube, as on hardware.
        compatible = s.type == VK_IMAGE_TYPE_2D && layer_count >= 6 &&
                     (s.create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0;
        break;
    case Shader::TextureType::ColorArrayCube:
        key.type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        key.layers = layer_count / 6 * 6;
        compatible = s.type == VK_IMAGE_TYPE_2D && layer_count >= 6 &&
                     (s.create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0;
        break;
    case Shader::TextureType::ColorArray2D:
        key.type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        key.layers = layer_count;
        compatible = s.type == VK_IMAGE_TYPE_2D || slices;
        break;
    case Shader::TextureType::Buffer:
        compatible = false;
        break;
    default:
        key.type = VK_IMAGE_VIEW_TYPE_2D;
        key.layers = 1;
        compatible = s.type == VK_IMAGE_TYPE_2D || slices;
        break;
    }
    if (slices && key.type != VK_IMAGE_VIEW_TYPE_3D) {
        key.levels = 1; // a 2D view of a 3D image addresses one level
    }
    if (is_image) {
        // A storage view needs the image's storage usage and a view format that can be stored:
        // the texture's own, or the UNORM format of an sRGB texture's bits (an NVN image of an
        // sRGB texture reads and writes the bits without sRGB conversion).
        const bool own_format = texture.host.storage;
        if (!own_format && texture.host.storage_view != VK_FORMAT_UNDEFINED) {
            key.format = texture.host.storage_view;
        }
        if ((s.usage & VK_IMAGE_USAGE_STORAGE_BIT) == 0 || s.astc_gpu ||
            (!own_format && texture.host.storage_view == VK_FORMAT_UNDEFINED)) {
            compatible = false;
        }
    }
    if (s.host.bc_standin && !ViewsBcStandin(key.format, s.host.format)) {
        // An sRGB view of a BC4/BC5 stand-in requires an upload in an sRGB-capable format.
        // Keep it in the plan so the upload can run before FinishImages resolves the view.
        compatible = compatible && !is_image && key.format == VK_FORMAT_UNDEFINED &&
                     s.standin_srgb_view;
    }
    slot.texture = &texture;
    slot.serial = texture.serial;
    slot.storage = &s;
    slot.storage_format = s.host.format;
    slot.kind = kind;
    slot.compatible = compatible;
    slot.key = key;
    return compatible;
}

std::shared_ptr<Texture> DrawContext::ScaledTextureFor(Texture& texture, bool graphics,
                                                       bool is_image, bool written) {
    Storage& s = *texture.storage;
    // A shader that writes a storage image writes the guest-sized image: its invocations are not
    // multiplied (the emulated GPU's blacklist), so a written image is never a twin. A graphics
    // draw samples twins only in a pass drawn at the scaled size; compute dispatches always do.
    if (written || !s.scaled || s.scale_owner != nullptr || s.samples != VK_SAMPLE_COUNT_1_BIT ||
        (graphics && !targets_scaled)) {
        return nullptr;
    }
    // Diagnostics: EDEN_NX2_RESCALE_COMPUTE_NATIVE=1 makes compute dispatches read the guest-sized images
    // (the twin is downscaled first), to tell a compute-side scaling fault from a graphics-side one.
    static const bool compute_native = [] {
        const char* v = std::getenv("EDEN_NX2_RESCALE_COMPUTE_NATIVE");
        return v != nullptr && v[0] == '1';
    }();
    if (!graphics && compute_native) {
        return nullptr;
    }
    Storage& twin_storage = *s.scaled;
    if (twin_storage.image_failed) {
        return nullptr;
    }
    bool use_twin = false;
    if (graphics && IsBoundTarget(&twin_storage)) {
        use_twin = true; // drawn by this very pass: the pass makes the twin current
    } else if (Rescale::TwinIsCurrent(s.scale_state) && !host->HostNeedsNativeUpdate(s)) {
        use_twin = impl.EnsureImage(twin_storage);
    }
    static_cast<void>(is_image);
    return use_twin ? impl.ScaledTextureOf(texture) : nullptr;
}

bool DrawContext::BuildDescriptors(PipelineBase& pipe, DrawPlan& plan, bool graphics) {
    plan.graphics = graphics;
    building_compute_layout = graphics ? nullptr : &pipe.compute_layout;
    ReplayPhases::Scope pre_phase{ReplayPhases::Phase::DescPre};
    const VC::DescriptorLayout& layout = pipe.descriptors;
    scratch_writes.clear();
    scratch_buffers.clear();
    scratch_images.clear();
    scratch_texel.clear();
    scratch_texel_formats.clear();
    size_t total = 0;
    for (const VC::DescriptorBinding& binding : layout.bindings) {
        total += binding.count;
    }
    scratch_writes.reserve(layout.bindings.size());
    scratch_buffers.reserve(total);
    scratch_images.reserve(total);

    prof_zero_size = false;
    std::array<BufferRef, BIND_STAGES> driver_bank{};
    std::array<BufferRef, BIND_STAGES> handle_bank{};
    // Untracked global memory: every pool is backed and its device address is in the table the
    // driver bank points at. The submission retains the pools the table covers (once per
    // submission and table, not per draw) and the table buffer; when the draw writes it counts as
    // a writer of all of them.
    const Context::Impl::RawGlobalTable* raw_table = nullptr;
    // The raw coverage diagnostic's miss ring (0: off), next to the table in the driver bank.
    u64 coverage_ring = 0;
    // Raw-store aliases to the mirrors or imported storage backing.
    const Context::Impl::RawWriteThroughTable* alias_table = nullptr;
    RawAliasHeader alias_header{};
    u64 alias_generation = 0;
    // Raw-global pointers bypass storage descriptors. Under TRY_STORAGE_VRAM, mirror written
    // imported pools before constructing the raw table so both paths receive the same address.
    if (layout.uses_raw_global_memory && impl.try_storage_vram) {
        for (const VC::DescriptorBinding& binding : layout.bindings) {
            if (binding.kind != VC::DescriptorKind::StorageBuffer || !binding.is_written) {
                continue;
            }
            for (u32 i = 0; i < binding.count; ++i) {
                const BufferBinding resolved = ResolveStorageBinding(binding, i);
                Pool* pool = nullptr;
                u64 pool_offset = 0;
                if (resolved.address != 0 && resolved.size != 0 &&
                    impl.ResolveBuffer(resolved.address, resolved.size, pool, pool_offset) &&
                    pool->backing == Pool::Backing::Imported &&
                    pool->size <= impl.try_storage_vram_max_bytes) {
                    impl.VramMirror(*pool, true);
                }
            }
        }
    }
    if (layout.uses_raw_global_memory) {
        raw_table = &impl.RawGlobalMemoryTable();
        impl.stats.raw_global_draws.fetch_add(1, std::memory_order_relaxed);
        InFlight& raw_flight = host->HostFlight();
        if (raw_noted_seq != raw_flight.seq || raw_noted_generation != raw_table->generation) {
            raw_noted_seq = raw_flight.seq;
            raw_noted_generation = raw_table->generation;
            for (const u64 serial : raw_table->pool_serials) {
                impl.NoteUse(serial, raw_flight.seq);
            }
        }
        if (raw_table->device && raw_flight.raw_table_kept != raw_table->device.get()) {
            raw_flight.raw_table_kept = raw_table->device.get();
            raw_flight.keepalive.push_back(raw_table->device);
        }
        plan.raw_global_writes = layout.stores_raw_global_memory;
        plan.raw_global = true;
        if (layout.raw_stores_written_through) {
            alias_table = &impl.RawStoreAliasTable();
            plan.raw_stores_written_through = true;
            alias_header = {alias_table->device.get(), alias_table->low, alias_table->high};
            alias_generation = alias_table->generation + 1;
            // The mirror buffers the stores reach live until the submission completes.
            if (alias_noted_seq != raw_flight.seq ||
                alias_noted_generation != alias_table->generation) {
                alias_noted_seq = raw_flight.seq;
                alias_noted_generation = alias_table->generation;
                for (const u64 serial : alias_table->pool_serials) {
                    impl.NoteUse(serial, raw_flight.seq);
                }
                if (alias_table->device) {
                    raw_flight.keepalive.push_back(alias_table->device);
                }
            }
        }
        if (VideoCommon::RawCoverageEnabled()) {
            coverage_ring = impl.RawCoverageRingFor(raw_flight.seq);
            if (coverage_ring != 0) {
                host->HostNeedHostReadBarrier();
            }
        }
    }
    VkImageView dummy_2d = VK_NULL_HANDLE;
    const VkSampler fallback_sampler = *resources.fallback_sampler;

    const auto note = [&](DescReason reason) { NoteFallback(graphics, reason); };
    // A buffer binding: resolves the range, records the plan, falls back to the dummy buffer.
    // `sink`: the stage and table slot of a storage binding, so that a written binding with no
    // buffer behind it gets its own sink slice (resources.SinkSlice) instead of the dummy.
    struct SinkSite {
        u32 stage;
        u32 slot;
    };
    // Low address bits the translated shaders add to their storage buffer offsets.
    const u64 storage_skew_mask =
        (std::max<u64>)(impl.device.GetStorageBufferAlignment(), 1) - 1;
    const auto buffer_info = [&](const BufferBinding& binding, bool write, bool uniform,
                                 const SinkSite* sink = nullptr) {
        const auto fallback = [&]() {
            if (write && !uniform && sink != nullptr) {
                return VkDescriptorBufferInfo{
                    resources.SinkBuffer(),
                    resources.SinkSlice(ProfStageHash(sink->stage), sink->stage, sink->slot),
                    DrawResources::SINK_SLICE_SIZE};
            }
            return VkDescriptorBufferInfo{resources.DummyBuffer(), 0, 4096};
        };
        u64 bound_size = binding.size;
        bool unsized = false;
        if (binding.address == 0 || (bound_size == 0 && uniform)) {
            const bool zero_size = binding.address != 0;
            if (uniform && sink != nullptr) {
                // Which draw references an empty uniform slot (once per program and slot).
                const u64 hash = ProfStageHash(sink->stage);
                // (looked up first: emplace allocates a node before it finds the key)
                const std::tuple<u64, u32, u32, u32> logged_key{
                    hash, sink->stage, zero_size ? 101u : 100u, sink->slot};
                if (!unbound_logged.contains(logged_key) &&
                    unbound_logged.insert(logged_key).second) {
                    // What else is bound: the uniform slots of this stage, and the other stages
                    // that have this slot (tells a slot the game leaves empty from one bound
                    // for another stage).
                    u32 stage_mask = 0;
                    for (u32 s = 0; s < BIND_STAGES; ++s) {
                        if (s != sink->stage && sink->slot < stages[s].uniform.size() &&
                            stages[s].uniform[sink->slot].address != 0) {
                            stage_mask |= 1u << s;
                        }
                    }
                    u32 slot_mask = 0;
                    for (u32 u = 0; u < 32 && u < stages[sink->stage].uniform.size(); ++u) {
                        if (stages[sink->stage].uniform[u].address != 0) {
                            slot_mask |= 1u << u;
                        }
                    }
                    std::string last_bind;
                    if (sink->slot == 4) {
                        const Slot4Bind& b = last_slot4_bind;
                        last_bind = b.stage == ~0u
                                        ? std::string{"; no slot-4 bind seen in any stage"}
                                        : fmt::format("; last slot-4 bind: stage {} first {} count "
                                                      "{} address {:#x} size {:#x} at submission "
                                                      "{} (now {})",
                                                      b.stage, b.first, b.count, b.address, b.size,
                                                      b.seq, host->HostFlight().seq);
                    }
                    LOG_INFO(Render_Vulkan,
                             "[nvn] uniform buffer slot {} of program {:016x} stage {} is bound with "
                             "{}: it reads zero (stage's bound slots {:#x}, slot bound in stages "
                             "{:#x}){}",
                             sink->slot, hash, sink->stage,
                             zero_size ? "an address and size 0" : "no address", slot_mask,
                             stage_mask, last_bind);
                }
            }
            // A constant buffer without an address or with size 0: every read is out of bounds
            // and returns zero.
            note(uniform ? (zero_size ? DescReason::UniformZeroSize : DescReason::UniformUnbound)
                         : DescReason::StorageUnbound);
            return fallback();
        }
        if (bound_size == 0) {
            if (Debug::Get().no_zero_size) {
                // Experiment (EDEN_NX2_NVN_NO_ZERO_SIZE): the dummy buffer, as before these
                // entries bound the rest of their pool.
                note(DescReason::StorageZeroSize);
                return fallback();
            }
            // A storage buffer bound with an address and size 0 is the rest of its pool: the
            // hardware loads and stores through the address and never looks at the size (nxnative
            // binds the address and counts the write as the rest of the buffer, nvn_mtl.m sbw_len).
            // Counted (StorageZeroSize) as a handled case.
            Pool* pool = nullptr;
            u64 pool_offset = 0;
            if (!host->HostResolvePoolRange(binding.address, 1, pool, pool_offset, "buffer")) {
                note(DescReason::StorageUnresolved);
                return fallback();
            }
            const u64 rest = (std::min<u64>)(pool->size - pool_offset, ZERO_SIZE_RANGE_MAX) & ~u64{3};
            note(DescReason::StorageZeroSize);
            if (rest == 0) {
                return fallback();
            }
            bound_size = rest;
            prof_zero_size = true;
            unsized = true;
        }
        u64 size = uniform ? (std::min)(bound_size, MAX_UNIFORM_RANGE) : bound_size;
        if (uniform) {
            // The driver binds uniform buffers in whole 256-byte units
            // (nvnCommandBufferBindUniformBuffer rounds the size up), so the range may run up to
            // 255 bytes past the end of its pool (or mapped virtual range, both 4 KiB granular):
            // bind the part up to that boundary. Only a range that ends just past a 4 KiB
            // boundary pays the extra (silent, cached) lookups.
            const u64 end = binding.address + size;
            const u64 boundary = end & ~u64{0xFFF};
            Pool* pool = nullptr;
            u64 pool_offset = 0;
            if (boundary > binding.address && end != boundary && end - boundary < 0x100 &&
                !impl.ResolveBuffer(binding.address, size, pool, pool_offset) &&
                impl.ResolveBuffer(binding.address, boundary - binding.address, pool,
                                   pool_offset)) {
                size = boundary - binding.address;
            }
        }
        // EDEN_NX2_NVN_UBO_SNAPSHOT: the bytes as of the submit call (nvn_uniform_snapshot.h).
        const size_t snapshot_range = uniform && !write && usnap.Active()
                                          ? usnap.Find(binding.address, size)
                                          : UniformSnapshotView::npos;
        BufferRef ref;
        const bool resolved = ResolveBuffer(binding.address, size, write, ref, ShadowPolicy::Defer);
        // Inline updates that cover the range are applied on top of the memory.
        bool overlaps = false;
        for (const InlineUpdate& update : inline_updates) {
            if (!unsized && update.address < binding.address + size &&
                binding.address < update.address + update.size) {
                overlaps = true;
                break;
            }
        }
        const bool misaligned = resolved && uniform && (ref.offset % 256) != 0;
        if (cs_mode != CostSplit::Mode::Count) [[unlikely]] {
            CostSplitNote(uniform ? CostSplit::Data::Uniform : CostSplit::Data::Storage, ref, size,
                          overlaps || misaligned);
        }
        if (overlaps || misaligned) {
            if (write) {
                host->HostUnsupported("Draw", "storage buffer under an inline uniform update");
            }
            // A private copy: memory (when readable) with the updates applied in order.
            u8* pointer = nullptr;
            const BufferRef copy = AllocArena(size, 256, &pointer);
            if (copy.buffer) {
                if (snapshot_range == UniformSnapshotView::npos) {
                    VC::PreRec::NoteRead(VC::PreRec::Cls::UniformCopy, binding.address, size);
                }
                const u8* source = snapshot_range != UniformSnapshotView::npos
                                       ? usnap.Bytes(snapshot_range, binding.address)
                                       : impl.GuestPointer(binding.address, size);
                if (VC::PreRec::Detail::ra_ahead && snapshot_range == UniformSnapshotView::npos)
                    [[unlikely]] {
                    // Record-ahead: taken again at the release (late binding). The bytes are
                    // built in host memory first and kept (RaUniformCopy::written), so the
                    // release compares them without reading the mapped arena back.
                    RaUniformCopy late{pointer, binding.address, size, {}, {}};
                    late.written.resize(static_cast<size_t>(size));
                    if (source) {
                        std::memcpy(late.written.data(), source, size);
                    } else {
                        std::memset(late.written.data(), 0, size);
                    }
                    for (const InlineUpdate& update : inline_updates) {
                        const u64 begin = (std::max)(update.address, binding.address);
                        const u64 end =
                            (std::min)(update.address + update.size, binding.address + size);
                        if (begin < end) {
                            const u8* from = update.data + (begin - update.address);
                            std::memcpy(late.written.data() + (begin - binding.address), from,
                                        end - begin);
                            late.patches.emplace_back(begin - binding.address,
                                                      std::vector<u8>(from, from + (end - begin)));
                        }
                    }
                    std::memcpy(pointer, late.written.data(), size);
                    impl.RaNoteUniformCopy(std::move(late));
                } else {
                    if (source) {
                        std::memcpy(pointer, source, size);
                    } else {
                        std::memset(pointer, 0, size);
                    }
                    for (const InlineUpdate& update : inline_updates) {
                        const u64 begin = (std::max)(update.address, binding.address);
                        const u64 end =
                            (std::min)(update.address + update.size, binding.address + size);
                        if (begin < end) {
                            std::memcpy(pointer + (begin - binding.address),
                                        update.data + (begin - update.address), end - begin);
                        }
                    }
                }
                return VkDescriptorBufferInfo{copy.buffer, copy.offset, size};
            }
        }
        if (snapshot_range != UniformSnapshotView::npos) {
            if (const auto info = SnapshotUniform(snapshot_range, binding.address, size)) {
                return *info;
            }
        }
        if (!resolved) {
            note(uniform ? DescReason::UniformUnresolved : DescReason::StorageUnresolved);
            return fallback();
        }
        // A written storage range of an imported pool lives in host memory: shader stores and
        // atomics would cross PCIe (15-19 ns per atomic measured). A small one is bound through a
        // device-local shadow for as long as nothing else uses the bytes (nvn_draw_shadow.cpp);
        // with pool mirrors every storage range of an imported pool is a candidate for the pool's
        // VRAM mirror (read-only ones too: their reads cross PCIe as well).
        const Debug::Config& debug = Debug::Get();
        const bool storage_candidate =
            !uniform && !unsized && (!layout.uses_raw_global_memory || impl.try_storage_vram) &&
            ref.pool->backing == Pool::Backing::Imported;
        // A read-only uniform range of an imported pool: served from the pool's mirror
        // (EDEN_NX2_TRY_UBO_MIRROR), which its first use creates.
        const bool ubo_candidate = uniform && !write && impl.ubo_mirror && ref.pool != nullptr &&
                                   ref.pool->backing == Pool::Backing::Imported;
        const bool shadowable =
            !texel_no_shadow && (ubo_candidate ||
            (storage_candidate && (impl.pool_mirror_mode != 0
                                       ? true
                                       : write && debug.shadow_storage && size <= debug.shadow_max_bytes)));
        plan.shadow_candidates |= shadowable;
        plan.UseRange(ref.pool, ref.pool_offset, size, write,
                      static_cast<u32>(scratch_buffers.size()), shadowable, ubo_candidate);
        plan.TagLastRange(ref.pool, uniform ? MirrorRawStats::Uniform : MirrorRawStats::Storage);
        if (cs_mode != CostSplit::Mode::Count && !write) [[unlikely]] {
            CostSplitToRing(uniform ? CostSplit::Data::Uniform : CostSplit::Data::Storage, ref,
                            binding.address, size);
        }
        return VkDescriptorBufferInfo{ref.buffer, ref.offset, size};
    };

    // Resolution scaling: a texture and an image descriptor each own a bit of the rescaling words
    // (the k-th one of the pipeline's stages in order, as the shader's `IsTextureScaled` counts).
    const bool rescaling = impl.RescaleFactor().Active();
    u32 texture_index = 0;
    u32 image_index = 0;
    pre_phase.Stop();
    for (const VC::DescriptorBinding& binding : layout.bindings) {
        const ReplayPhases::Scope binding_phase{
            !ReplayPhases::Enabled() ? ReplayPhases::Phase::DescUniform
            : binding.kind == VC::DescriptorKind::UniformBuffer
                ? (binding.role == VC::DescriptorRole::UniformBuffer
                       ? ReplayPhases::Phase::DescUniform
                       : ReplayPhases::Phase::DescBank)
            : binding.kind == VC::DescriptorKind::StorageBuffer ? ReplayPhases::Phase::DescStorage
                                                                : ReplayPhases::Phase::DescImage};
        const u32 stage = static_cast<u32>(binding.stage);
        const u32 count = binding.count;
        VkWriteDescriptorSet write{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = nullptr,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = binding.binding,
            .dstArrayElement = 0,
            .descriptorCount = count,
            .descriptorType = static_cast<VkDescriptorType>(binding.kind),
            .pImageInfo = nullptr,
            .pBufferInfo = nullptr,
            .pTexelBufferView = nullptr,
        };
        switch (binding.kind) {
        case VC::DescriptorKind::UniformBuffer: {
            const size_t first = scratch_buffers.size();
            for (u32 i = 0; i < count; ++i) {
                switch (binding.role) {
                case VC::DescriptorRole::DriverBank: {
                    BufferRef& ref = driver_bank[stage];
                    if (!ref.buffer) {
                        if (binding.stage == VC::ShaderStage::Compute) {
                            u8* pointer = nullptr;
                            ref = AllocArena(DRIVER_BANK_SIZE, 256, &pointer);
                            FillComputeBank(pipe.compute_layout, pointer);
                            if (raw_table != nullptr) {
                                WriteRawGlobalTable(raw_table->device.get(), coverage_ring,
                                                    std::span<u8>{pointer, DRIVER_BANK_SIZE},
                                                    alias_header);
                            }
                        } else {
                            // The arena copy of the last build serves every draw of the
                            // submission until what the bank is made of changes.
                            BankCache& cache = driver_banks[stage];
                            const u64 seq = host->HostFlight().seq;
                            const u64 raw_generation = raw_table ? raw_table->generation + 1 : 0;
                            const void* raw_device = raw_table ? raw_table->device.get() : nullptr;
                            if (cache.seq != seq || cache.a != storage_gen[stage] ||
                                cache.b != push_gen[0] || cache.c != raw_generation ||
                                cache.d != raw_device || cache.e != mesh_dims_gen ||
                                cache.f != coverage_ring || cache.g != alias_generation) {
                                u8* pointer = nullptr;
                                cache.ref = AllocArena(DRIVER_BANK_SIZE, 256, &pointer);
                                ++counters.driver_bank_uploads;
                                ReplayPhases::Count(ReplayPhases::Counter::DriverBanks);
                                FillDriverBank(stage, stages[stage], push_constants[0], mesh_dims,
                                               pointer);
                                if (raw_table != nullptr) {
                                    WriteRawGlobalTable(raw_table->device.get(), coverage_ring,
                                                        std::span<u8>{pointer, DRIVER_BANK_SIZE},
                                                        alias_header);
                                }
                                cache.seq = seq;
                                cache.a = storage_gen[stage];
                                cache.b = push_gen[0];
                                cache.c = raw_generation;
                                cache.d = raw_device;
                                cache.e = mesh_dims_gen;
                                cache.f = coverage_ring;
                                cache.g = alias_generation;
                            }
                            ref = cache.ref;
                        }
                    }
                    scratch_buffers.push_back({ref.buffer, ref.offset, DRIVER_BANK_SIZE});
                    break;
                }
                case VC::DescriptorRole::HandleTable: {
                    BufferRef& ref = handle_bank[stage];
                    if (!ref.buffer) {
                        BankCache& cache = handle_banks[stage];
                        const u64 seq = host->HostFlight().seq;
                        if (cache.seq != seq || cache.a != handle_gen[stage]) {
                            u8* pointer = nullptr;
                            cache.ref = AllocArena(VC::HandleBankEnd, 256, &pointer);
                            ++counters.handle_bank_uploads;
                            ReplayPhases::Count(ReplayPhases::Counter::HandleBanks);
                            FillHandleBank(stages[stage], pointer);
                            cache.seq = seq;
                            cache.a = handle_gen[stage];
                        }
                        ref = cache.ref;
                    }
                    scratch_buffers.push_back({ref.buffer, ref.offset, VC::HandleBankEnd});
                    break;
                }
                case VC::DescriptorRole::ProgramConstants:
                    scratch_buffers.push_back(
                        {resources.ProgramConstants(pipe, stage), 0, VK_WHOLE_SIZE});
                    break;
                default: {
                    const u32 slot = binding.slot + i;
                    if (slot == VC::PushConstantSlot &&
                        (slot >= stages[stage].uniform.size() ||
                         stages[stage].uniform[slot].address == 0 ||
                         stages[stage].uniform[slot].size == 0)) {
                        // The push constants, where NVN2 shaders read them (bank 24), when the
                        // game bound no uniform buffer at that slot.
                        const BufferRef ref = PushConstantBankRef(stage == STAGE_COMPUTE ? 1 : 0);
                        ++counters.push_constant_bank_binds;
                        scratch_buffers.push_back(
                            {ref.buffer, ref.offset, VC::PushConstantBankSize});
                        break;
                    }
                    const SinkSite site{stage, slot};
                    scratch_buffers.push_back(buffer_info(
                        slot < stages[stage].uniform.size() ? stages[stage].uniform[slot]
                                                            : BufferBinding{},
                        false, true, &site));
                    break;
                }
                }
            }
            write.pBufferInfo = &scratch_buffers[first];
            break;
        }
        case VC::DescriptorKind::StorageBuffer: {
            const size_t first = scratch_buffers.size();
            for (u32 i = 0; i < count; ++i) {
                const u32 slot = binding.slot + i;
                BufferBinding resolved = ResolveStorageBinding(binding, i);
                if (resolved.address == 0 || resolved.size == 0) {
                    LogUnboundStorage(graphics, pipe, binding, slot, resolved);
                }
                // The shader's offsets into a storage buffer are relative to the buffer address
                // aligned down to the host's storage buffer offset alignment (StorageOffset of
                // the global memory to storage buffer pass adds the low bits of the pointer it
                // reads from the bank), as EvaluateHandleProgram's are: the descriptor starts at
                // that aligned address. Bound at the address itself, every load and store landed
                // those low bits further on. Xenoblade Chronicles 2's upscaling network keeps its
                // weights at an address 8 bytes past a multiple of 16: each weight matrix was
                // read two words late, which showed as a dot pattern over the whole picture.
                if (const u64 skew = resolved.address & storage_skew_mask; skew != 0) [[unlikely]] {
                    Pool* skew_pool = nullptr;
                    u64 skew_offset = 0;
                    const u64 aligned_size = resolved.size != 0 ? resolved.size + skew : 0;
                    if (impl.ResolveBuffer(resolved.address - skew,
                                           (std::max<u64>)(aligned_size, skew + 1), skew_pool,
                                           skew_offset)) {
                        resolved.address -= skew;
                        resolved.size = aligned_size;
                    }
                }
                const SinkSite site{stage, slot};
                scratch_buffers.push_back(buffer_info(resolved, binding.is_written, false, &site));
            }
            write.pBufferInfo = &scratch_buffers[first];
            break;
        }
        case VC::DescriptorKind::CombinedImageSampler:
        case VC::DescriptorKind::StorageImage: {
            const bool is_image = binding.kind == VC::DescriptorKind::StorageImage;
            const size_t first = scratch_images.size();
            bool binding_scaled = false;
            for (u32 i = 0; i < count; ++i) {
                const VC::HandleRef texture_ref = VC::HandleElement(binding.texture, i);
                const VC::HandleRef sampler_ref = VC::HandleElement(binding.sampler, i);
                u32 texture_word =
                    ReadBindingHandleWord(layout, binding, texture_ref,
                                          is_image ? VC::HandleWordKind::Image
                                                   : VC::HandleWordKind::Texture)
                        .value_or(0);
                if (!is_image && texture_ref.source == VC::HandleSource::UniformBuffer &&
                    sampler_ref.source == VC::HandleSource::UniformBuffer) {
                    // Two stored words, either of which may be the texture's: ORed as the shader
                    // does (each field of each word moved into the replay's pool numbering).
                    texture_word |=
                        ReadHandleWord(stage, sampler_ref, VC::HandleWordKind::Texture).value_or(0);
                }
                const u32 sampler_word =
                    sampler_ref.source != VC::HandleSource::None
                        ? ReadHandleWord(stage, sampler_ref, VC::HandleWordKind::SeparateSampler)
                              .value_or(0)
                        : 0;
                const std::shared_ptr<Texture>& game_texture =
                    TextureOfId(VC::TextureIdOf(texture_word));
                // Resolution scaling: a texture the setting scaled is read at the scaled size when
                // this draw (or dispatch) can (ScaledTextureFor); `texture` is then its twin.
                std::shared_ptr<Texture> twin;
                if (rescaling && game_texture && game_texture->storage &&
                    !game_texture->storage->image_failed) {
                    twin = ScaledTextureFor(*game_texture, graphics, is_image,
                                            is_image && binding.is_written);
                }
                const std::shared_ptr<Texture>& texture = twin ? twin : game_texture;
                // The image view is made in phase B (FinishImages): the image of a storage does
                // not exist until its first use, so this only resolves what to bind.
                VkDescriptorImageInfo info{fallback_sampler, VK_NULL_HANDLE,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                bool bound = false;
                bool view_anisotropy = false;
                if (texture && texture->storage && !texture->storage->image_failed) {
                    Storage& s = *texture->storage;
                    ViewKey key{};
                    const bool compatible = ViewKeyOf(*texture, s, binding.type, is_image, key);
                    view_anisotropy =
                        compatible && ViewSupportsAnisotropy(key.format, key.type, key.levels);
                    if (compatible) {
                        const bool depth = s.host.depth || s.host.stencil;
                        // The scratch copy of a depth target has no attachment usage: it is
                        // sampled in SHADER_READ_ONLY (DEPTH_STENCIL_READ_ONLY needs the usage).
                        VkImageLayout wanted =
                            is_image ? VK_IMAGE_LAYOUT_GENERAL
                            : depth && (s.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0
                                ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                     : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        // A colour image in GENERAL (a shader wrote it as a storage image) is
                        // sampled where it is: GENERAL allows every device access (Vulkan spec,
                        // "Image Layouts"), so a write-then-sample chain (compute mip and blur
                        // passes) does not flip its layout, with a barrier and a pass break, at
                        // every use. NVN has no layouts; the game's barriers order the chain, and
                        // PrepareOutsidePass keeps the pending barrier for them.
                        if (!is_image && !depth && s.current_layout == VK_IMAGE_LAYOUT_GENERAL) {
                            wanted = VK_IMAGE_LAYOUT_GENERAL;
                            ++counters.sampled_in_general;
                        }
                        Texture* view_texture = texture.get();
                        bool scratch = false;
                        bound = true;
                        if (graphics && IsBoundTarget(&s)) {
                            // A render target of this very draw: the pass writes it, so sample a
                            // copy of it made before the pass (copy-on-read).
                            bound = false;
                            {
                                const bool real = TargetOverlapsView(s, key);
                                ++(real ? counters.feedback_overlapping : counters.feedback_disjoint);
                                if (FeedbackStatsOn()) {
                                    std::string slots;
                                    for (u32 t = 0; t < color_target_count; ++t) {
                                        if (color_targets[t].texture && color_targets[t].texture->storage.get() == &s) {
                                            slots += fmt::format("{}c{}:m{:x}", slots.empty() ? "" : ",", t,
                                                                 VC::ChannelMaskState::Channels(fixed.channel_mask, static_cast<s32>(t)));
                                        }
                                    }
                                    if (depth_target.texture && depth_target.texture->storage.get() == &s) {
                                        slots += slots.empty() ? "depth" : ",depth";
                                    }
                                    ++FeedbackStatsData().events[fmt::format(
                                        "{}x{} fmt {} {} targets {} of {} sampled L{} {} {}", s.extent.width, s.extent.height,
                                        static_cast<int>(s.host.format), (s.host.depth || s.host.stencil) ? "depth" : "colour",
                                        slots, color_target_count, key.base_level, real ? "overlap" : "disjoint",
                                        is_image ? "image" : "texture")];
                                }
                                if (Debug::Get().feedback_log && feedback_logged++ < 40) {
                                    LOG_INFO(Render_Vulkan,
                                             "[nvn] feedback: {}x{}x{} levels {} layers {} format {} samples {}; "
                                             "sampled level {}+{} layer {}+{} type {}; overlap {}",
                                             s.extent.width, s.extent.height, s.extent.depth, s.levels,
                                             s.layers, static_cast<int>(s.host.format),
                                             static_cast<int>(s.samples), key.base_level, key.levels,
                                             key.base_layer, key.layers, static_cast<int>(key.type), real);
                                    for (u32 t = 0; t < color_target_count; ++t) {
                                        if (color_targets[t].texture &&
                                            color_targets[t].texture->storage.get() == &s) {
                                            LOG_INFO(Render_Vulkan,
                                                     "[nvn]   target {}: level {} layer {} set_layers {} nlayers {}",
                                                     t, color_targets[t].ref.texture.level,
                                                     color_targets[t].ref.texture.layer,
                                                     color_targets[t].ref.view.set_layers,
                                                     color_targets[t].ref.view.nlayers);
                                        }
                                    }
                                }
                            }
                            // Read-only image loads can use a pre-draw snapshot just like a
                            // sampled texture. Writes/atomics cannot: they must reach the original.
                            const bool storage_read = is_image && !binding.is_written && !depth &&
                                impl.device.IsFormatSupported(s.host.format, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT, FormatType::Optimal) &&
                                impl.device.IsFormatSupported(key.format, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT, FormatType::Optimal);
                            if ((is_image && !storage_read) || s.samples != VK_SAMPLE_COUNT_1_BIT) {
                                ++counters.feedback_unsupported;
                                host->HostUnsupported(
                                    "Draw", fmt::format("render target {:#x} is also bound as a {} in "
                                                        "the same draw",
                                                        texture->serial,
                                                        is_image ? "storage image"
                                                                 : "multisampled texture"));
                            } else {
                                DrawPlan::FeedbackCopy* entry = nullptr;
                                for (DrawPlan::FeedbackCopy& existing : plan.feedback) {
                                    if (existing.source == texture->storage && existing.retype_layers == 0 &&
                                        ((existing.scratch->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) == storage_read) {
                                        entry = &existing;
                                        break;
                                    }
                                }
                                if (!entry) {
                                    DrawResources::Scratch* made = resources.GetScratch(
                                        s, static_cast<u32>(plan.feedback.size()), storage_read);
                                    if (made) {
                                        plan.feedback.push_back({texture->storage, made->storage,
                                                                 made->texture, key.base_level,
                                                                 key.levels, key.base_layer,
                                                                 key.layers});
                                        entry = &plan.feedback.back();
                                    }
                                } else {
                                    const u32 level_end = (std::max)(entry->level + entry->levels,
                                                                     key.base_level + key.levels);
                                    const u32 layer_end = (std::max)(entry->layer + entry->layers,
                                                                     key.base_layer + key.layers);
                                    entry->level = (std::min)(entry->level, key.base_level);
                                    entry->layer = (std::min)(entry->layer, key.base_layer);
                                    entry->levels = level_end - entry->level;
                                    entry->layers = layer_end - entry->layer;
                                }
                                if (entry) {
                                    view_texture = entry->scratch_texture.get();
                                    scratch = true;
                                    bound = true;
                                    wanted = storage_read ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                    plan.UseImage(entry->scratch, wanted);
                                } else {
                                    ++counters.feedback_unsupported;
                                    host->HostUnsupported(
                                        "Draw", "no scratch image for a render target that is also "
                                                "sampled");
                                }
                            }
                        } else {
                            plan.UseImage(texture->storage, wanted, !is_image);
                            if (is_image && binding.is_written) {
                                plan.image_writes = true;
                                s.contents_valid = true;
                            }
                        }
                        if (bound) {
                            if (twin) {
                                binding_scaled = true;
                                impl.NoteUse(game_texture->serial, host->HostFlight().seq);
                                ++impl.stats.rescale_twin_samples;
                            }
                            info.imageLayout = wanted;
                            plan.bindings.push_back({static_cast<u32>(scratch_images.size()),
                                                     view_texture, key,
                                                     DummyViewType(binding.type), is_image,
                                                     scratch});
                        }
                    } else {
                        // A 1x1x1 2D placeholder where the shader samples a 3D or cube texture:
                        // sample a one-texel image of the shader's type holding its texel (what
                        // the hardware returns for a single texel), refreshed by a copy per draw.
                        const bool typed_target =
                            binding.type == Shader::TextureType::Color3D ||
                            binding.type == Shader::TextureType::ColorCube ||
                            binding.type == Shader::TextureType::ColorArrayCube;
                        // EDEN_NX2_NVN_NO_RETYPE=1: diagnostic, bind the null view instead.
                        static const bool no_retype = [] {
                            const char* v = std::getenv("EDEN_NX2_NVN_NO_RETYPE");
                            return v != nullptr && v[0] != 0 && v[0] != 48;
                        }();
                        if (typed_target && !no_retype && !is_image && s.type == VK_IMAGE_TYPE_2D &&
                            s.levels == 1 && s.layers == 1 &&
                            (binding.type == Shader::TextureType::Color3D ||
                             s.extent.width == s.extent.height) &&
                            s.layers == 1 && s.samples == VK_SAMPLE_COUNT_1_BIT &&
                            !s.host.depth && !s.host.stencil) {
                            const bool cube = binding.type != Shader::TextureType::Color3D;
                            // The scratch takes the source's host format, which is only final once
                            // its image exists: a smart ASTC stand-in picks its BC format when the
                            // image is made (DK Bananza: BC3 planned, BC4 made), and a copy between
                            // BC3 and BC4 (16- and 8-byte blocks) read past the source's memory
                            // (DMA page fault, device lost). Making the image records nothing.
                            if (!s.image) {
                                impl.EnsureImage(s);
                            }
                            DrawResources::Scratch* made =
                                s.image ? resources.GetRetypedScratch(
                                              s, 200u + static_cast<u32>(binding.type), cube)
                                        : nullptr;
                            if (made) {
                                if (placeholder_logged
                                        .insert(texture->serial << 8 ^ static_cast<u64>(binding.type))
                                        .second) {
                                    LOG_INFO(Render_Vulkan,
                                             "[nvn] texture {:#x} ({}x{} 2D, format {:#x}) is "
                                             "sampled as {} by program {:016x} stage {}: bound as "
                                             "a one-texel {} holding its texel (host vkfmt {}, "
                                             "sparse {}, origin {}, contents {}, image {})",
                                             texture->serial, s.extent.width, s.extent.height,
                                             s.desc.format, cube ? "a cube" : "a 3D texture",
                                             ProfStageHash(stage), stage,
                                             cube ? "cube" : "3D texture",
                                             static_cast<int>(s.host.format), s.sparse != nullptr,
                                             static_cast<int>(s.origin), s.contents_valid,
                                             static_cast<bool>(s.image));
                                }
                                const u32 faces = cube ? 6u : 1u;
                                bool have_copy = false;
                                for (const DrawPlan::FeedbackCopy& existing : plan.feedback) {
                                    have_copy |= existing.source == texture->storage &&
                                                 existing.scratch == made->storage;
                                }
                                if (!have_copy) {
                                    plan.feedback.push_back({texture->storage, made->storage,
                                                             made->texture, 0, 1, 0, 1, faces});
                                }
                                key.type = !cube ? VK_IMAGE_VIEW_TYPE_3D
                                           : binding.type == Shader::TextureType::ColorCube
                                               ? VK_IMAGE_VIEW_TYPE_CUBE
                                               : VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
                                key.base_level = 0;
                                key.levels = 1;
                                key.base_layer = 0;
                                key.layers = faces;
                                const VkImageLayout typed_layout =
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                plan.UseImage(made->storage, typed_layout);
                                info.imageLayout = typed_layout;
                                plan.bindings.push_back({static_cast<u32>(scratch_images.size()),
                                                         made->texture.get(), key,
                                                         DummyViewType(binding.type), is_image,
                                                         true});
                                bound = true;
                            }
                        }
                        if (!bound &&
                            incompatible_logged.insert(texture->serial << 8 ^ static_cast<u64>(binding.type)).second) {
                            // Which ids of the pool name this texture (a placeholder is registered
                            // at many) and what it is.
                            const std::vector<u64>& table = submission->texture_pool_snapshot.Values();
                            size_t registered = 0;
                            u32 first_id = 0;
                            u32 last_id = 0;
                            for (u32 id = 0; id < table.size(); ++id) {
                                if (table[id] == texture->serial) {
                                    first_id = registered == 0 ? id : first_id;
                                    last_id = id;
                                    ++registered;
                                }
                            }
                            LOG_WARNING(Render_Vulkan,
                                        "[nvn] texture {:#x} is {}x{}x{} format {} levels {}; registered at "
                                        "{} ids of the pool ({}..{}); the shader samples it as type {}",
                                        texture->serial, s.extent.width, s.extent.height, s.extent.depth,
                                        static_cast<int>(s.host.format), s.levels, registered, first_id, last_id,
                                        static_cast<int>(binding.type));
                        }
                        if (!bound) {
                        host->HostUnsupported(
                            "Draw",
                            fmt::format("texture {:#x} (target {}{}, format {:#x}{}, image type {}) cannot be bound as "
                                        "{} of shader type {}: stage {} handle word {:#x} <- source {} slot {} bank {} "
                                        "offset {:#x}, texture id {} (pool base {})",
                                        texture->serial, texture->desc.target,
                                        texture->desc.view.set_target
                                            ? fmt::format(", view target {}", texture->desc.view.target)
                                            : std::string{},
                                        texture->desc.format,
                                        texture->desc.view.set_format
                                            ? fmt::format(", view format {:#x}", texture->desc.view.format)
                                            : std::string{},
                                        static_cast<int>(s.type), is_image ? "a storage image" : "a texture",
                                        static_cast<int>(binding.type), stage,
                                        texture_word, static_cast<int>(texture_ref.source),
                                        texture_ref.slot, texture_ref.bank, texture_ref.byte_offset,
                                        VC::TextureIdOf(texture_word), texture_pool_base));
                        }
                    }
                }
                if (!bound) {
                    ++counters.descriptors_unsupported;
                    const std::string detail =
                        Debug::Tracing()
                            ? fmt::format("stage{} word={:#x} tex={:x} target={} shader_type={} src={} slot={} bank={} off={:#x} id={}", stage,
                                          texture_word, texture ? texture->serial : 0,
                                          texture ? texture->desc.target : -1,
                                          static_cast<int>(binding.type),
                                          static_cast<int>(texture_ref.source), texture_ref.slot,
                                          texture_ref.bank, texture_ref.byte_offset,
                                          VC::TextureIdOf(texture_word))
                            : std::string{};
                    if (!texture) {
                        static std::atomic<u32> logged_no_handle[2]{};
                        if (texture_word != 0 &&
                            logged_no_handle[graphics ? 0 : 1].fetch_add(1, std::memory_order_relaxed) < 40) {
                            u64 program = 0;
                            if (stage < VC::ShaderStageCount) {
                                if (const auto it = resources.program_hashes.find(stages[stage].program_serial);
                                    it != resources.program_hashes.end()) {
                                    program = it->second[stage];
                                }
                            }
                            LOG_WARNING(Render_Vulkan,
                                        "[nvn] texture handle names no texture ({}): program {:016x} "
                                        "stage {} word {:#x} id {} sampler {} src {} slot {} bank {} "
                                        "off {:#x} shader type {} pool base {}",
                                        graphics ? "graphics" : "compute", program, stage,
                                        texture_word, VC::TextureIdOf(texture_word),
                                        texture_word >> 20, static_cast<int>(texture_ref.source),
                                        texture_ref.slot, texture_ref.bank, texture_ref.byte_offset,
                                        static_cast<int>(binding.type), texture_pool_base);
                        }
                        NoteFallback(graphics, DescReason::TextureNoHandle, detail);
                    } else if (!texture->storage || texture->storage->image_failed) {
                        NoteFallback(graphics, DescReason::TextureNoStorage, detail);
                    } else {
                        NoteFallback(graphics, DescReason::TextureIncompatible, detail);
                    }
                    info.imageView = resources.DummyView(DummyViewType(binding.type));
                    info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    if (is_image) {
                        // A storage image needs GENERAL: no dummy can satisfy it; skip the write.
                        info.imageView = VK_NULL_HANDLE;
                    }
                }
                u64 noted_sampler = 0;
                if (!is_image) {
                    const u32 sampler_id = ((sampler_ref.source != VC::HandleSource::None
                                                 ? (texture_word | sampler_word)
                                                 : texture_word)) >> 20;
                    const u64 serial = SamplerSerialOfId(sampler_id);
                    noted_sampler = serial;
                    info.sampler = serial != 0 ? SamplerOf(sampler_id, serial, view_anisotropy)
                                               : fallback_sampler;
                    if (serial != 0) {
                        impl.NoteUse(serial, host->HostFlight().seq);
                    }
                } else {
                    info.sampler = VK_NULL_HANDLE;
                }
                if (diag_bindings && !plan.bindings.empty() &&
                    plan.bindings.back().index == scratch_images.size()) {
                    DrawPlan::ImageBinding& noted = plan.bindings.back();
                    noted.game_texture = game_texture;
                    noted.stage = stage;
                    noted.slot = texture_ref.slot;
                    noted.sampler_serial = noted_sampler;
                }
                scratch_images.push_back(info);
            }
            (void)dummy_2d;
            if (binding_scaled) {
                if (is_image) {
                    plan.rescale_words.SetImage(image_index);
                } else {
                    plan.rescale_words.SetTexture(texture_index);
                }
            }
            ++(is_image ? image_index : texture_index);
            write.pImageInfo = &scratch_images[first];
            break;
        }
        default: {
            // Texture buffers (NVN texture target BUFFER): a range of a memory pool read as
            // texels. Planned like a storage range, bound through a buffer view that
            // FinishTexelBuffers makes once the range's buffer is final.
            const bool storage_texel = binding.kind == VC::DescriptorKind::StorageTexelBuffer;
            const size_t first = scratch_buffers.size();
            const size_t first_format = scratch_texel_formats.size();
            bool planned = true;
            for (u32 i = 0; i < count && planned; ++i) {
                const VC::HandleRef texture_ref = VC::HandleElement(binding.texture, i);
                const u32 texture_word =
                    ReadBindingHandleWord(layout, binding, texture_ref,
                                          storage_texel ? VC::HandleWordKind::Image
                                                        : VC::HandleWordKind::Texture)
                        .value_or(0);
                const std::shared_ptr<Texture>& texture =
                    TextureOfId(VC::TextureIdOf(texture_word));
                planned = false;
                if (!texture || texture->desc.target != static_cast<s32>(TexTarget::Buffer) ||
                    texture->host.format == VK_FORMAT_UNDEFINED) {
                    break;
                }
                const auto pool = impl.pools.find(texture->desc.pool_serial);
                const u64 bytes = u64{texture->desc.width} *
                                  VideoCore::Surface::BytesPerBlock(texture->host.pixel_format);
                if (pool == impl.pools.end() || bytes == 0) {
                    break;
                }
                texel_no_shadow = true;
                const VkDescriptorBufferInfo info = buffer_info(
                    BufferBinding{pool->second->address + texture->desc.pool_offset, bytes},
                    storage_texel && binding.is_written, false);
                texel_no_shadow = false;
                if (info.buffer == resources.DummyBuffer() || info.range != bytes) {
                    break;
                }
                scratch_texel_formats.emplace_back(static_cast<u32>(scratch_buffers.size()),
                                                   texture->host.format);
                scratch_buffers.push_back(info);
                planned = true;
            }
            if (!planned) {
                scratch_buffers.resize(first);
                scratch_texel_formats.resize(first_format);
                ++counters.descriptors_unsupported;
                note(DescReason::TexelBuffer);
                host->HostUnsupported("Draw", "a texel buffer descriptor names no texture buffer");
                continue;
            }
            scratch_texel.push_back({static_cast<u32>(scratch_writes.size()),
                                     static_cast<u32>(first_format), count});
            break;
        }
        }
        scratch_writes.push_back(write);
    }
    const ReplayPhases::Scope pool_plan_phase{ReplayPhases::Phase::DescPoolPlan};
    if (layout.UsesTexturePool() && !PlanTexturePool(pipe, plan, graphics)) {
        return false;
    }
    return true;
}

TexturePoolSet* DrawContext::TexturePool() {
    if (texture_pool || texture_pool_failed) {
        return texture_pool.get();
    }
    auto created = std::make_unique<TexturePoolSet>(impl, resources, queue);
    if (!created->Ok()) {
        texture_pool_failed = true;
        return nullptr;
    }
    texture_pool = std::move(created);
    return texture_pool.get();
}

bool DrawContext::PlanTexturePool(const PipelineBase& pipe, DrawPlan& plan, bool graphics) {
    const auto started = std::chrono::steady_clock::now();
    TexturePoolSet* const pool = TexturePool();
    if (pool == nullptr) {
        ++counters.descriptors_unsupported;
        host->HostUnsupported("Draw", "the texture pool descriptor set could not be created");
        return false;
    }
    const u64 seq = host->HostFlight().seq;
    if (!graphics && PoolPremarkEnabled()) {
        PremarkTexturePool(pipe, *pool);
    }
    const u64 generation =
        pool->BeginDraw(pipe.descriptors.texture_pool_types, impl.presents_recorded,
                        texture_pool_base, sampler_pool_base, seq);
    if (!graphics && PoolTraceEnabled()) [[unlikely]] {
        u64 hash = 0;
        if (const auto it = resources.program_hashes.find(stages[STAGE_COMPUTE].program_serial);
            it != resources.program_hashes.end()) {
            hash = it->second[STAGE_COMPUTE];
        }
        LOG_INFO(Render_Vulkan,
                 "[nvn] pool trace: dispatch f{} prog={:016x} flight {}: {} views requested ({} "
                 "by pre-marks, {} by GPU marks so far), premark {}",
                 impl.presents_recorded + 1, hash, seq, pool->RequestedViews().size(),
                 pool->PremarkedViews(), pool->GpuMarkedViews(),
                 PoolPremarkEnabled() ? "on" : "off");
    }
    // Every submission has its own id snapshot (SubmissionItem addresses are reused: compare
    // the seq, which is unique).
    const u64 submission_seq = submission != nullptr ? submission->seq : ~u64{0};
    if (generation != pool_generation || submission_seq != pool_submission_seq) {
        ResolveTexturePool(*pool);
        pool_generation = generation;
        pool_submission_seq = submission_seq;
    }
    // Only what needs something enters the plan: on a resolve every image (contents, the image
    // for its views), else an image whose layout moved away from the one the set names (a
    // shadow map drawn again since). A render target of this draw stays as it is: not moved,
    // and not copied as the per-draw path does (copy-on-read): its element keeps the read-only
    // layout the set states while the image is an attachment, valid only while the draw does
    // not look it up (a feedback loop on the console too). Counted as target-of-draw images.
    const size_t images_before = plan.images.size();
    u32 targets = 0;
    for (PoolImage& image : pool_images) {
        image.plan_index = POOL_NOT_PLANNED;
        Storage& s = *image.texture->storage;
        if (graphics && IsBoundTarget(&s)) {
            targets += image.live ? 1u : 0u;
            continue;
        }
        if (!pool_views_pending && s.image && s.current_layout == image.set_layout) {
            continue;
        }
        image.plan_index = UsePoolImage(plan, image.texture->storage, image.wanted, images_before);
    }
    if (targets != 0) {
        pool->NoteTargetOfDraw(targets);
    }
    pool->AddPlanTime(std::chrono::steady_clock::now() - started);
    return true;
}

namespace {

/// Whether a pool lookup of one of the image types in `type_mask` (DescriptorLayout::
/// texture_pool_types) can take a texture of NVN target `target`: the type the texture was made
/// as, and the cases ViewKeyOf serves besides (a 2D texture looked up as a 2D array and the
/// reverse, a cube lookup of six array layers, an array lookup of the slices of a 3D texture).
/// Kirby Air Riders makes the textures of its one-probe volumes as plain 2D textures (8x8x1,
/// 16x16x1, 1x1x1) and looks them up as 2D arrays like the others: half the textures its bake
/// samples. What bounds the cost is POOL_PREMARK_MAX_VIEWS, not the type.
bool PoolLookupTakes(u32 type_mask, s32 target) {
    using Type = Shader::TextureType;
    const auto bit = [](Type type) { return 1u << static_cast<u32>(type); };
    u32 types = 0;
    switch (static_cast<TexTarget>(target)) {
    case TexTarget::Dim1D:
        types = bit(Type::Color1D);
        break;
    case TexTarget::Dim1DArray:
        types = bit(Type::ColorArray1D);
        break;
    case TexTarget::Dim2D:
    case TexTarget::Rectangle:
        types = bit(Type::Color2D) | bit(Type::Color2DRect) | bit(Type::ColorArray2D);
        break;
    case TexTarget::Dim2DArray:
        types = bit(Type::ColorArray2D) | bit(Type::Color2D) | bit(Type::Color2DRect) |
                bit(Type::ColorCube) | bit(Type::ColorArrayCube);
        break;
    case TexTarget::Dim3D:
        types = bit(Type::Color3D) | bit(Type::ColorArray2D);
        break;
    case TexTarget::Cubemap:
    case TexTarget::CubemapArray:
        types = bit(Type::ColorCube) | bit(Type::ColorArrayCube);
        break;
    default:
        break;
    }
    return (types & type_mask) != 0;
}

/// A uniform buffer that names more pool textures than this is not pre-marked (it is logged once):
/// requesting them uploads and resolves each one.
constexpr size_t POOL_PREMARK_MAX_VIEWS = 1024;
/// A uniform buffer that names fewer pool textures than this is not taken for a handle table: its
/// words are per-draw constants that name a texture by accident (Kirby Air Riders' per-object block
/// of the bake holds a width and a count, e.g. 960 and 1, both ids of live 2D textures; taking
/// them requested about a hundred textures nothing samples and a resolve for each new one).
constexpr size_t POOL_PREMARK_MIN_VIEWS = 4;

} // Anonymous namespace

void DrawContext::PremarkTexturePool(const PipelineBase& pipe, TexturePoolSet& pool) {
    if (VC::PreRec::Detail::ra_ahead) [[unlikely]] {
        return; // recorded ahead of the guest's writes: the buffers may not be final
    }
    const VC::DescriptorLayout& layout = pipe.descriptors;
    const u32 type_mask = layout.texture_pool_types;
    VC::GuestMemory* const memory = impl.guest.load(std::memory_order_acquire);
    if (type_mask == 0 || memory == nullptr) {
        return;
    }
    const StageBindings& bound = stages[STAGE_COMPUTE];
    const u64 submission_seq = submission != nullptr ? submission->seq : ~u64{0};
    pool_premark_views.clear();
    pool_premark_samplers.clear();
    for (const VC::DescriptorBinding& binding : layout.bindings) {
        if (binding.kind != VC::DescriptorKind::UniformBuffer ||
            binding.role != VC::DescriptorRole::UniformBuffer ||
            binding.stage != VC::ShaderStage::Compute) {
            continue;
        }
        for (u32 i = 0; i < binding.count; ++i) {
            const u32 slot = binding.slot + i;
            if (slot >= bound.uniform.size() || slot >= pool_premark_memo.size()) {
                continue;
            }
            const BufferBinding& uniform = bound.uniform[slot];
            // A uniform buffer is at most 64 KiB (NVN); whole words only.
            const u64 size = (std::min<u64>)(uniform.size, 0x10000) & ~u64{3};
            if (uniform.address == 0 || size == 0) {
                continue;
            }
            // The bytes as the dispatch reads them: guest memory (or the uniform snapshot of the
            // submission) with this submission's inline updates on top, as FreezeOracle reads.
            pool_premark_bytes.resize(size);
            VC::PreRec::NoteRead(VC::PreRec::Cls::OracleUniform, uniform.address, size);
            if (!ReadSnapshotBytes(uniform.address, pool_premark_bytes.data(), size) &&
                !memory->Read(uniform.address, pool_premark_bytes.data(), size)) {
                continue;
            }
            for (const InlineUpdate& update : inline_updates) {
                const u64 lo = (std::max)(update.address, uniform.address);
                const u64 hi = (std::min)(update.address + update.size, uniform.address + size);
                if (lo < hi) {
                    std::memcpy(pool_premark_bytes.data() + (lo - uniform.address),
                                update.data + (lo - update.address), hi - lo);
                }
            }
            const u64 hash = Common::CityHash64(
                reinterpret_cast<const char*>(pool_premark_bytes.data()), size);
            PoolPremarkMemo& memo = pool_premark_memo[slot];
            if (memo.address != uniform.address || memo.size != size || memo.hash != hash ||
                memo.submission_seq != submission_seq || memo.type_mask != type_mask ||
                memo.texture_base != texture_pool_base || memo.sampler_base != sampler_pool_base) {
                memo.address = uniform.address;
                memo.size = size;
                memo.hash = hash;
                memo.submission_seq = submission_seq;
                memo.type_mask = type_mask;
                memo.texture_base = texture_pool_base;
                memo.sampler_base = sampler_pool_base;
                memo.views.clear();
                memo.samplers.clear();
                u32 trace_words = 0;
                u32 trace_no_sampler = 0;
                u32 trace_no_texture = 0;
                std::array<u32, 12> trace_wrong_type{};
                // Every word that is a handle of a live texture the lookups can take (uniform
                // words hold pool-relative ids, as the shader indexes the pool with them). In a
                // handle table any other word (a count, a float) that happens to name such a
                // texture is requested too: harmless, the texture is resolved without being
                // sampled.
                for (u64 offset = 0; offset < size; offset += sizeof(u32)) {
                    u32 word;
                    std::memcpy(&word, pool_premark_bytes.data() + offset, sizeof(word));
                    const u32 index = VC::TextureIdOf(word);
                    if (index == 0 || index >= POOL_VIEW_CAPACITY - 1) {
                        continue;
                    }
                    ++trace_words;
                    const u32 sampler = VC::SamplerIdOf(word);
                    if (sampler != 0 && SamplerSerialOfId(sampler_pool_base + sampler) == 0) {
                        ++trace_no_sampler;
                        continue; // the upper bits name no sampler: not a handle
                    }
                    const std::shared_ptr<Texture>& texture =
                        TextureOfId(texture_pool_base + index);
                    if (!texture) {
                        ++trace_no_texture;
                        continue;
                    }
                    if (!PoolLookupTakes(type_mask, texture->desc.target)) {
                        ++trace_wrong_type[(std::min<u32>)(static_cast<u32>(texture->desc.target),
                                                          11u)];
                        continue;
                    }
                    memo.views.push_back(index);
                    if (sampler != 0) {
                        memo.samplers.push_back(sampler);
                    }
                }
                std::ranges::sort(memo.views);
                memo.views.erase(std::unique(memo.views.begin(), memo.views.end()),
                                 memo.views.end());
                std::ranges::sort(memo.samplers);
                memo.samplers.erase(std::unique(memo.samplers.begin(), memo.samplers.end()),
                                    memo.samplers.end());
                if (PoolTraceEnabled()) [[unlikely]] {
                    std::string wrong;
                    for (u32 target = 0; target < trace_wrong_type.size(); ++target) {
                        if (trace_wrong_type[target] != 0) {
                            wrong += fmt::format(" t{}:{}", target, trace_wrong_type[target]);
                        }
                    }
                    LOG_INFO(Render_Vulkan,
                             "[nvn] pool trace: scan f{} slot {} {:#x}/{:#x} types {:#x}: {} id "
                             "words, {} taken{}; rejected: sampler {} no texture {} other target "
                             "[{}]",
                             impl.presents_recorded + 1, slot, uniform.address, size, type_mask,
                             trace_words, memo.views.size(),
                             memo.views.size() < POOL_PREMARK_MIN_VIEWS && !memo.views.empty()
                                 ? " (ignored: not a handle table)"
                                 : "",
                             trace_no_sampler, trace_no_texture, wrong);
                }
                if (memo.views.size() < POOL_PREMARK_MIN_VIEWS) {
                    memo.views.clear();
                    memo.samplers.clear();
                }
                if (memo.views.size() > POOL_PREMARK_MAX_VIEWS) {
                    static std::atomic<u32> logged{0};
                    if (logged.fetch_add(1, std::memory_order_relaxed) < 4) {
                        LOG_WARNING(Render_Vulkan,
                                    "[nvn] texture pool: uniform slot {} ({:#x} bytes) names {} "
                                    "pool textures, more than {}: not pre-marked (its lookups "
                                    "wait for their feedback marks)",
                                    slot, size, memo.views.size(), POOL_PREMARK_MAX_VIEWS);
                    }
                    memo.views.clear();
                    memo.samplers.clear();
                }
            }
            pool_premark_views.insert(pool_premark_views.end(), memo.views.begin(),
                                      memo.views.end());
            pool_premark_samplers.insert(pool_premark_samplers.end(), memo.samplers.begin(),
                                         memo.samplers.end());
        }
    }
    // The sampler half of a looked-up handle can come from a bound slot instead (the shader ORs
    // the words): the samplers the compute stage has bound (global ids, rebased by the recorder).
    const auto bound_sampler = [&](u64 handle) {
        const u32 id = VC::SamplerIdOf(static_cast<u32>(handle));
        if (id != 0 && id >= sampler_pool_base) {
            pool_premark_samplers.push_back(id - sampler_pool_base);
        }
    };
    for (const u64 handle : bound.combined) {
        bound_sampler(handle);
    }
    for (const u64 handle : bound.separate_sampler) {
        bound_sampler(handle);
    }
    const bool views_added = pool.RequestViews(pool_premark_views);
    const bool samplers_added = pool.RequestSamplers(pool_premark_samplers);
    if ((views_added || samplers_added) && PoolTraceEnabled()) [[unlikely]] {
        LOG_INFO(Render_Vulkan,
                 "[nvn] pool trace: pre-mark f{}: {} views and {} samplers named by the uniform "
                 "buffers / bound slots, new: views {} samplers {}",
                 impl.presents_recorded + 1, pool_premark_views.size(),
                 pool_premark_samplers.size(), views_added, samplers_added);
    }
}

void DrawContext::ResolveTexturePool(TexturePoolSet& pool) {
    pool.BeginResolve();
    pool_images.clear();
    pool_entries.clear();
    pool_image_of.clear();
    pool_dead.clear();
    const u32 slots = pool.UsedSlots();
    for (const u32 index : pool.RequestedViews()) {
        const std::shared_ptr<Texture>& texture = TextureOfId(texture_pool_base + index);
        if (!texture) {
            pool_dead.push_back(index); // superseded or unregistered id: drops out now
            continue;
        }
        if (!texture->storage || texture->storage->image_failed) {
            continue;
        }
        Storage& s = *texture->storage;
        // The view arrays are single-sampled float arrays: anything else stays null there.
        if (s.samples != VK_SAMPLE_COUNT_1_BIT ||
            VideoCore::Surface::IsPixelFormatInteger(texture->host.pixel_format)) {
            continue;
        }
        const size_t entries_before = pool_entries.size();
        u32 image_index = static_cast<u32>(pool_images.size());
        if (const auto it = pool_image_of.find(&s); it != pool_image_of.end()) {
            image_index = it->second;
        }
        for (u32 slot = 0; slot < POOL_VIEW_TYPES.size(); ++slot) {
            if (!((slots >> slot) & 1)) {
                continue;
            }
            ViewKey key{};
            if (!ViewKeyOf(*texture, s, POOL_VIEW_TYPES[slot], false, key) ||
                key.aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
                continue; // another image type, or stencil (integer) bits
            }
            pool_entries.push_back({index, slot, image_index, texture.get(), texture->serial, key});
        }
        if (pool_entries.size() == entries_before) {
            continue;
        }
        pool.NoteResolvedTexture(texture->serial);
        if (PoolTraceEnabled() && pool_trace_described.insert(texture->serial).second)
            [[unlikely]] {
            LOG_INFO(Render_Vulkan,
                     "[nvn] pool trace: resolve f{} element {}: {}x{}x{} fmt {:#x} target {} "
                     "levels {} origin {} usage {:#x} image {} layout {} view_of {:x} serial {:x}",
                     impl.presents_recorded + 1, index, texture->desc.width,
                     texture->desc.height, texture->desc.depth, texture->desc.format,
                     texture->desc.target, texture->desc.levels, static_cast<int>(s.origin),
                     static_cast<u32>(s.usage), s.image ? "yes" : "no",
                     static_cast<int>(s.current_layout), texture->desc.view_of, texture->serial);
        }
        if (s.origin == StorageOrigin::None) [[unlikely]] {
            static std::atomic<u32> logged_empty{0};
            if (logged_empty.fetch_add(1, std::memory_order_relaxed) < 64) {
                LOG_INFO(Render_Vulkan,
                         "[nvn] texture pool resolves a texture with no contents yet: id {} {}x{}x{} "
                         "fmt {:#x} image {} layout {}",
                         index, texture->desc.width, texture->desc.height, texture->desc.depth,
                         texture->desc.format, s.image ? "yes" : "no",
                         static_cast<int>(s.current_layout));
            }
        }
        if (image_index != pool_images.size()) {
            continue;
        }
        const bool depth = s.host.depth || s.host.stencil;
        // As the per-draw textures (BuildDescriptors): depth targets are sampled read-only, a
        // colour image a shader wrote is sampled where it is (GENERAL).
        VkImageLayout wanted = depth && (s.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0
                                   ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                   : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        if (!depth && s.current_layout == VK_IMAGE_LAYOUT_GENERAL) {
            wanted = VK_IMAGE_LAYOUT_GENERAL;
        }
        pool_image_of.emplace(&s, image_index);
        pool_images.push_back({texture.get(), wanted, wanted, POOL_NOT_PLANNED, false});
    }
    for (const u32 index : pool_dead) {
        pool.DropDead(index);
    }
    for (const u32 index : pool.RequestedSamplers()) {
        const u32 id = sampler_pool_base + index;
        const u64 serial = SamplerSerialOfId(id);
        // The guest's own sampler (no anisotropy boost: view and sampler meet in the shader).
        pool.SetSampler(index, serial != 0 ? SamplerOf(id, serial, false) : VkSampler{VK_NULL_HANDLE},
                        serial);
    }
    pool_views_pending = true;
}

size_t DrawContext::UsePoolImage(DrawPlan& plan, const std::shared_ptr<Storage>& storage,
                                 VkImageLayout layout, size_t before) {
    // DrawPlan::UseImage searches every use; pool images are distinct, only the draw's own
    // images can hold one already.
    for (size_t i = 0; i < before; ++i) {
        DrawPlan::ImageUse& use = plan.images[i];
        if (use.owner == storage) {
            if (use.layout != layout) {
                use.layout = VK_IMAGE_LAYOUT_GENERAL;
            }
            return i;
        }
    }
    plan.images.push_back({storage, layout, false, false, true});
    return plan.images.size() - 1;
}

VkDescriptorSet DrawContext::FinishTexturePool(DrawPlan& plan) {
    const auto started = std::chrono::steady_clock::now();
    TexturePoolSet* const pool = TexturePool();
    if (pool == nullptr) {
        return VK_NULL_HANDLE;
    }
    const auto layout_of = [&plan](const PoolImage& image) {
        return image.plan_index != POOL_NOT_PLANNED ? plan.images[image.plan_index].layout
                                                    : image.wanted;
    };
    // The images the desired contents name, in the layouts they state (Commit stamps their use
    // and checks them before a stale bind).
    const auto collect_held = [this] {
        pool_held.clear();
        for (const PoolImage& image : pool_images) {
            if (image.live) {
                pool_held.push_back({image.texture->storage, image.set_layout});
            }
        }
    };
    if (pool_views_pending) {
        pool_views_pending = false;
        for (PoolImage& image : pool_images) {
            image.set_layout = layout_of(image);
            image.live = false;
        }
        for (const PoolEntry& entry : pool_entries) {
            const Storage& storage = *entry.texture->storage;
            ViewKey key = entry.key;
            if (storage.host.bc_standin && !ViewsBcStandin(key.format, storage.host.format)) {
                // As FinishImages: preparing the upload can replace the backing after planning.
                key.format = StandinViewFormat(entry.texture->host, storage.host);
                key.swizzle = PackSwizzle(ComposeStandinSwizzle(TextureSwizzle(*entry.texture),
                                                              BcStandinOf(storage.host)));
            }
            const VkImageView view = storage.image && key.format != VK_FORMAT_UNDEFINED
                                         ? resources.GetView(*entry.texture, key)
                                         : VK_NULL_HANDLE;
            if (view == VK_NULL_HANDLE) {
                continue; // null until the next resolve (EndResolve)
            }
            if (storage.origin == StorageOrigin::None) [[unlikely]] {
                static std::atomic<u32> logged_bound_empty{0};
                if (logged_bound_empty.fetch_add(1, std::memory_order_relaxed) < 64) {
                    LOG_INFO(Render_Vulkan,
                             "[nvn] texture pool binds a view of an image with no contents: id {} "
                             "{}x{}x{} fmt {:#x} layout {}",
                             entry.index, entry.texture->desc.width, entry.texture->desc.height,
                             entry.texture->desc.depth, entry.texture->desc.format,
                             static_cast<int>(storage.current_layout));
                }
            }
            pool->SetView(entry.index, entry.slot, view, pool_images[entry.image].set_layout,
                          entry.serial);
            pool_images[entry.image].live = true;
        }
        collect_held();
        pool->EndResolve(static_cast<u32>(pool_held.size()));
    } else {
        bool moved = false;
        for (u32 i = 0; i < pool_images.size(); ++i) {
            PoolImage& image = pool_images[i];
            if (image.plan_index == POOL_NOT_PLANNED) {
                continue;
            }
            const VkImageLayout layout = layout_of(image);
            if (layout == image.set_layout) {
                continue;
            }
            image.set_layout = layout;
            moved = true;
            for (const PoolEntry& entry : pool_entries) {
                if (entry.image == i) {
                    pool->UpdateLayout(entry.index, entry.slot, layout);
                }
            }
        }
        if (moved) {
            collect_held();
        }
    }
    InFlight& flight = host->HostFlight();
    const VkDescriptorSet set = pool->Commit(flight.seq, pool_held, flight.keepalive);
    pool->AddPlanTime(std::chrono::steady_clock::now() - started);
    return set;
}

bool DrawContext::IsBoundTarget(const Storage* storage) const {
    for (u32 i = 0; i < color_target_count; ++i) {
        if (color_targets[i].texture && color_targets[i].texture->storage.get() == storage) {
            return true;
        }
    }
    return depth_target.texture && depth_target.texture->storage.get() == storage;
}

bool DrawContext::TargetOverlapsView(const Storage& storage, const ViewKey& key) const {
    const auto overlaps = [&](const TargetBinding& target) {
        if (!target.texture || target.texture->storage.get() != &storage) {
            return false;
        }
        const u32 level = target.ref.texture.level;
        const u32 layer = target.ref.texture.layer;
        const u32 total = storage.type == VK_IMAGE_TYPE_3D
                              ? (std::max)(storage.extent.depth >> level, 1u)
                              : storage.layers;
        u32 count = target.ref.view.set_layers && target.ref.view.nlayers != 0
                        ? target.ref.view.nlayers
                        : total;
        count = (std::min)((std::max)(count, 1u), total > layer ? total - layer : 1u);
        const bool levels_overlap = level >= key.base_level && level < key.base_level + key.levels;
        const bool layers_overlap = layer < key.base_layer + key.layers && key.base_layer < layer + count;
        return levels_overlap && layers_overlap;
    };
    for (u32 i = 0; i < color_target_count; ++i) {
        if (overlaps(color_targets[i])) {
            return true;
        }
    }
    return overlaps(depth_target);
}

void DrawContext::RecordFeedbackCopies(DrawPlan& plan) {
    if (!plan.feedback.empty()) {
        feedback_reuse_count = 0; // EDEN_NX2_NVN_FEEDBACK_REUSE: the next draws may reuse these copies
        feedback_copy_program = stages[1].program_serial; // the fragment program that made them
    }
    if (FeedbackStatsOn() && !plan.feedback.empty()) {
        FeedbackStats& st = FeedbackStatsData();
        ++st.draws_with_feedback;
        st.sources += plan.feedback.size();
        const u64 before = FeedbackStatsData().last_report;
        if (FeedbackStatsMaybeReport(impl.presents_recorded)) {
            const double frames = static_cast<double>(impl.presents_recorded - before);
            std::string causes;
            for (size_t i = 0; i < feedback_passend_causes.size(); ++i) {
                if (feedback_passend_causes[i] != 0) {
                    causes += fmt::format(" {} {:.1f}", BreakCauseName(static_cast<BreakCause>(i)),
                                          static_cast<double>(feedback_passend_causes[i]) / frames);
                }
            }
            LOG_INFO(Render_Vulkan, "[nvn] feedback stats  epoch moves per present: game barriers {:.1f}, target changes {:.1f}; pass ends by cause:{}",
                     static_cast<double>(feedback_epoch_bumps[0]) / frames, static_cast<double>(feedback_epoch_bumps[1]) / frames, causes);
            feedback_epoch_bumps = {};
            feedback_passend_causes = {};
        }
    }
    GpuProf::Flight* const prof = plan.feedback.empty() ? nullptr : ProfFlight();
    const GpuProf::Scope prof_scope{
        prof, prof ? host->HostCmd() : vk::CommandBuffer{},
        prof ? GpuProf::Tag{.kind = GpuProf::Kind::Copy,
                            .count = static_cast<u32>(plan.feedback.size()),
                            .hash_a = GpuProf::SUB_FEEDBACK,
                            .format = static_cast<s32>(plan.feedback.front().source->host.format),
                            .width = plan.feedback.front().source->extent.width,
                            .height = plan.feedback.front().source->extent.height}
             : GpuProf::Tag{}};
    for (const DrawPlan::FeedbackCopy& copy : plan.feedback) {
        Storage& source = *copy.source;
        Storage& scratch = *copy.scratch;
        host->HostNoteTouched(copy.source);
        host->HostNoteTouched(copy.scratch);
        if (host->HostNeedsCommands(source, false)) {
            host->HostEnsureContents(source, false);
        }
        if (!source.image || !scratch.image) {
            continue; // FinishImages binds a dummy for a view that cannot be made
        }
        {
            const std::array<std::pair<Storage*, VkImageLayout>, 2> layouts{{
                {&source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                {&scratch, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL},
            }};
            host->HostTransitionMany(layouts);
        }
        host->HostFlushBarrier();
        static const bool boot_diag = [] {
            const char* v = std::getenv("EDEN_NX2_NVN_BOOT_DIAG");
            return v != nullptr && *v != '\0' && v[0] != '0';
        }();
        if (boot_diag && impl.presents_recorded < 2) {
            // EDEN_NX2_NVN_BOOT_DIAG=1: the frame-1 feedback copies with both images' memory sizes.
            const auto mem = [&](const Storage& x) {
                return impl.device.GetLogical().GetImageMemoryRequirements(*x.image).size;
            };
            LOG_INFO(Render_Vulkan,
                     "[nvn] f{} feedback copy src {:#x} {}x{}x{} L{} A{} fmt {} mem {} -> dst {:#x} "
                     "{}x{}x{} L{} A{} mem {}; copy L{}+{} A{}+{} retype {}",
                     impl.presents_recorded + 1, reinterpret_cast<uintptr_t>(*source.image),
                     source.extent.width, source.extent.height, source.extent.depth, source.levels,
                     source.layers, static_cast<int>(source.host.format), mem(source),
                     reinterpret_cast<uintptr_t>(*scratch.image), scratch.extent.width,
                     scratch.extent.height, scratch.extent.depth, scratch.levels, scratch.layers,
                     mem(scratch), copy.level, copy.levels, copy.layer, copy.layers,
                     copy.retype_layers);
        }
        if (copy.retype_layers != 0) {
            if (source.host.format != scratch.host.format) {
                // The source was recreated in another format after the plan chose the scratch
                // (a stand-in refit). vkCmdCopyImage between formats of different block sizes
                // reads past the source's memory; the scratch keeps its last texel this draw.
                host->HostUnsupported("Draw", "one-texel placeholder copy skipped: the source "
                                              "changed format after the plan");
                continue;
            }
            // A 1x1x1 2D placeholder sampled as 3D or cube: its single texel goes to the typed
            // scratch (a 2D layer copies to a 3D depth slice and to every cube face).
            for (u32 face = 0; face < copy.retype_layers; ++face) {
                const VkImageCopy region{
                    .srcSubresource = {.aspectMask = source.aspect, .mipLevel = 0,
                                       .baseArrayLayer = 0, .layerCount = 1},
                    .srcOffset = {0, 0, 0},
                    .dstSubresource = {.aspectMask = source.aspect, .mipLevel = 0,
                                       .baseArrayLayer = scratch.type == VK_IMAGE_TYPE_3D ? 0u : face,
                                       .layerCount = 1},
                    .dstOffset = {0, 0, 0},
                    .extent = {source.extent.width, source.extent.height, 1},
                };
                host->HostCmd().CopyImage(*source.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                          *scratch.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                          region);
            }
            host->HostMarkWritten();
            ++counters.placeholder_copies;
            continue;
        }
        const bool is_3d = source.type == VK_IMAGE_TYPE_3D;
        for (u32 level = copy.level; level < copy.level + copy.levels; ++level) {
            const VkImageSubresourceLayers subresource{
                .aspectMask = source.aspect,
                .mipLevel = level,
                .baseArrayLayer = is_3d ? 0u : copy.layer,
                .layerCount = is_3d ? 1u : copy.layers,
            };
            const VkImageCopy region{
                .srcSubresource = subresource,
                .srcOffset = {0, 0, 0},
                .dstSubresource = subresource,
                .dstOffset = {0, 0, 0},
                .extent = {(std::max)(source.extent.width >> level, 1u),
                           (std::max)(source.extent.height >> level, 1u),
                           is_3d ? (std::max)(source.extent.depth >> level, 1u) : 1u},
            };
            host->HostCmd().CopyImage(*source.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                      *scratch.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
        }
        host->HostMarkWritten();
        if (DrawResources::Scratch* record = resources.FindScratch(scratch)) {
            record->copied.Record(copy.source, this, render_target_epoch.value,
                                  {copy.level, copy.levels, copy.layer, copy.layers});
        }
        ++counters.feedback_copies;
        ++((source.host.depth || source.host.stencil) ? counters.feedback_depth
                                                      : counters.feedback_color);
        if (source.feedback_epoch == render_target_epoch.value) {
            ++counters.feedback_repeat;
        }
        source.feedback_epoch = render_target_epoch.value;
    }
}

void DrawContext::PruneFreshFeedback(DrawPlan& plan) {
    // EDEN_NX2_NVN_FEEDBACK_REUSE=<n> (experiment): a scratch copy made earlier in this render pass is reused for up
    // to n draws although the pass wrote the target since (the draws see the target as it was at the copy, not their
    // predecessors' writes). Measures what the per-draw copies cost; not exact rendering.
    static const u32 reuse_env = [] {
        const char* v = std::getenv("EDEN_NX2_NVN_FEEDBACK_REUSE");
        return v != nullptr ? static_cast<u32>(std::strtoul(v, nullptr, 10)) : 0u;
    }();
    // EDEN_NX2_NVN_FEEDBACK_REUSE_FILE=<path> (A/B experiment): the reuse is on only while that file exists,
    // checked every 1024 calls, so one session can compare both.
    static const char* const reuse_file = std::getenv("EDEN_NX2_NVN_FEEDBACK_REUSE_FILE");
    static u32 reuse_calls = 0;
    static bool reuse_file_on = false;
    if (reuse_file != nullptr && (reuse_calls++ & 1023) == 0) {
        std::error_code ec;
        const bool on = std::filesystem::exists(reuse_file, ec);
        if (on != reuse_file_on) {
            LOG_INFO(Render_Vulkan, "[nvn] feedback reuse {} (flag file)", on ? "on" : "off");
        }
        reuse_file_on = on;
    }
    const u32 reuse = reuse_file != nullptr ? (reuse_file_on ? reuse_env : 0u) : reuse_env;
    // EDEN_NX2_NVN_FEEDBACK_REUSE_PROGRAM=1: reuse only for draws of the fragment program that made the copies (the
    // grass's many draws share theirs); any other effect that samples its targets gets a fresh, exact copy.
    static const bool reuse_same_program = [] {
        const char* v = std::getenv("EDEN_NX2_NVN_FEEDBACK_REUSE_PROGRAM");
        return v != nullptr && v[0] == '1';
    }();
    constexpr u32 kFragmentStage = 1; // NVN stage order (nvn_pipeline_impl.h STAGE_FRAGMENT)
    const bool program_ok = !reuse_same_program || stages[kFragmentStage].program_serial == feedback_copy_program;
    std::erase_if(plan.feedback, [&](const DrawPlan::FeedbackCopy& copy) {
        if (copy.retype_layers != 0 || (copy.scratch->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) {
            return false; // storage feedback reads the contents immediately before this draw
        }
        const DrawResources::Scratch* record = resources.FindScratch(*copy.scratch);
        if (reuse != 0 && program_ok && record != nullptr && feedback_reuse_count < reuse &&
            record->copied.Serves(copy.source, this, record->copied.epoch,
                                  {copy.level, copy.levels, copy.layer, copy.layers}) &&
            !host->HostNeedsCommands(*copy.source, false)) {
            ++feedback_reuse_count;
            ++counters.feedback_skipped;
            return true;
        }
        if (!record ||
            !record->copied.Serves(copy.source, this, render_target_epoch.value,
                                   {copy.level, copy.levels, copy.layer, copy.layers})) {
            return false;
        }
        if (host->HostNeedsCommands(*copy.source, false)) {
            return false; // the guest changed the bytes: the scratch is stale
        }
        ++counters.feedback_skipped;
        return true;
    });
}

bool DrawContext::PrepareOutsidePass(DrawPlan& plan) {
    namespace Phases = ReplayPhases;
    bool need = false;
    BreakCause cause = BreakCause::FeedbackCopy;
    Phases::Scope report_phase{Phases::Phase::OutReport};
    // A counter report of the open pass is written when the pass ends. A draw that writes its
    // bytes (or any pool through raw global memory) must come after it; a draw that reads them
    // only once a game barrier ordered the report (pass_reports_ordered, see Op::Barrier): before
    // that the read is not ordered after the report on the console either.
    if (pass_open && host->HostReportsPending()) {
        bool uses_report = plan.raw_global_writes || (pass_reports_ordered && plan.raw_global);
        for (const DrawPlan::RangeUse& use : plan.ranges) {
            uses_report = uses_report ||
                          ((use.write || pass_reports_ordered) &&
                           host->HostReportPending(*use.pool, use.offset, use.size));
        }
        if (uses_report) {
            cause = BreakCause::ReportRead;
            need = true;
        }
    }
    report_phase.Stop();
    // A game barrier that orders earlier work was kept inside this pass (it had no shader writes
    // then). Vulkan does not order a later draw's shader writes after the earlier draws' reads
    // inside one render pass, so a writing draw after it ends the pass: XC2 writes the next
    // light's object matrices from a vertex shader right after the shadow draws that read them
    // (ORDER_PRIMITIVES between them); without this the draws saw some of the new matrices.
    if (!need && pass_open && pass_order_pending &&
        (plan.image_writes || plan.raw_global_writes ||
         std::any_of(plan.ranges.begin(), plan.ranges.end(),
                     [](const DrawPlan::RangeUse& use) { return use.write; }))) {
        cause = BreakCause::Barrier;
        need = true;
        ++counters.barrier_write_breaks;
    }
    // Every storage the draw uses gets its image (lazily created) and the question "would loading
    // its contents record commands" answered BEFORE the pass is begun or continued.
    Phases::Scope images_phase{Phases::Phase::OutImages};
    for (DrawPlan::ImageUse& use : plan.images) {
        Storage& s = *use.owner;
        use.needs_contents = host->HostNeedsCommands(s, false);
        use.skip = !s.image;
        if (!use.skip && s.current_layout != use.layout &&
            (s.current_layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
             s.current_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) &&
            (use.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
             use.layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)) {
            NoteFlipTarget(use.owner, use.layout);
        }
        if (!use.skip && (use.needs_contents || s.current_layout != use.layout)) {
            if (!need) {
                cause = use.needs_contents ? BreakCause::ContentsUpload : BreakCause::LayoutChange;
                if (pass_open && Debug::Get().op_log &&
                    Debug::FrameSelected(impl.presents_recorded + 1)) {
                    LOG_INFO(Render_Vulkan,
                             "[nvn] pass break ({}): {}x{} format {} layout {} -> {} contents {} "
                             "origin {}",
                             BreakCauseName(cause), s.extent.width, s.extent.height,
                             static_cast<int>(s.host.format), static_cast<int>(s.current_layout),
                             static_cast<int>(use.layout), use.needs_contents,
                             static_cast<int>(s.origin));
                }
            }
            need = true;
        }
    }
    images_phase.Stop();
    Phases::Scope ranges_phase{Phases::Phase::OutRanges};
    for (const DrawPlan::RangeUse& use : plan.ranges) {
        MirrorRawStats::consumer_hint = use.consumer;
        if (use.pool->backing == Pool::Backing::Mirror &&
            host->HostMirrorNeedsUpload(*use.pool, use.offset, use.size)) {
            if (!need) {
                cause = BreakCause::MirrorUpload;
            }
            need = true;
        }
    }
    MirrorRawStats::consumer_hint = MirrorRawStats::Other;
    // Storage shadows: a use of the plan that the live shadows cannot serve ends the pass (the
    // shadow is copied back outside it).
    ranges_phase.Stop();
    Phases::Scope shadow_phase{Phases::Phase::OutShadow};
    ShadowDecision shadow;
    if (plan.shadow_candidates || !shadows.empty()) {
        shadow = ClassifyShadows(plan);
        if (shadow.flush_needed) {
            if (!need) {
                cause = BreakCause::ShadowAlias;
            }
            need = true;
        }
    }
    shadow_phase.Stop();
    Phases::Scope feedback_phase{Phases::Phase::OutFeedback};
    if (!plan.feedback.empty()) {
        // EDEN_NX2_NVN_FEEDBACK_NO_PRUNE=1 (diagnostic): every feedback copy is made again.
        static const bool no_prune = [] {
            const char* value = std::getenv("EDEN_NX2_NVN_FEEDBACK_NO_PRUNE");
            return value != nullptr && value[0] == '1';
        }();
        if (!need && pass_open && !no_prune) {
            // Only the copies a still-current scratch cannot serve end the pass.
            PruneFreshFeedback(plan);
        }
        if (!plan.feedback.empty()) {
            if (!need) {
                cause = BreakCause::FeedbackCopy;
            }
            need = true;
        }
    }
    feedback_phase.Stop();
    if (need && pass_open && Debug::Tracing()) {
        ++dbg.break_reasons[BreakCauseName(cause)];
    }
    if (need && pass_open) {
        EndPass(cause);
        if (cause == BreakCause::Barrier) {
            host->HostMarkWritten();
        }
    }
    Phases::Scope apply_phase{pass_open ? Phases::Phase::OutOpen : Phases::Phase::OutClosed};
    if (!pass_open) {
        RecordFeedbackCopies(plan);
        transition_scratch.clear();
        for (DrawPlan::ImageUse& use : plan.images) {
            if (use.skip) {
                continue;
            }
            Storage& s = *use.owner;
            host->HostNoteTouched(use.owner);
            if (use.needs_contents) {
                host->HostEnsureContents(s, false);
            }
            if (use.sample_only) {
                // Sampled in GENERAL only where the image is (BuildDescriptors): when loading the
                // contents moved it out, it is sampled read-only. A sampled use never moves an
                // image into GENERAL, which would note a GPU write it does not make.
                if (use.layout == VK_IMAGE_LAYOUT_GENERAL &&
                    s.current_layout != VK_IMAGE_LAYOUT_GENERAL) {
                    use.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                }
                if (s.current_layout == use.layout) {
                    continue; // nothing to record, and sampling writes nothing
                }
            }
            transition_scratch.emplace_back(&s, use.layout);
        }
        host->HostTransitionMany(transition_scratch);
        for (const DrawPlan::RangeUse& use : plan.ranges) {
            if (use.pool->backing == Pool::Backing::Mirror) {
                MirrorRawStats::consumer_hint = use.consumer;
                host->HostUploadRange(*use.pool, use.offset, use.size);
            }
        }
        MirrorRawStats::consumer_hint = MirrorRawStats::Other;
        if (shadow.any) {
            ApplyShadows(plan, true);
        }
        // A dispatch orders after earlier dispatches only as NVN does (behind a game barrier);
        // the replay's own commands above flushed for themselves.
        if (plan.graphics) {
            host->HostFlushBarrier();
        } else {
            host->HostFlushBarrierBeforeDispatch();
        }
    } else {
        for (const DrawPlan::ImageUse& use : plan.images) {
            if (!use.skip) {
                host->HostNoteTouched(use.owner);
            }
        }
        if (shadow.any) {
            ApplyShadows(plan, false);
        }
    }
    apply_phase.Stop();
    const Phases::Scope writes_phase{Phases::Phase::OutWrites};
    for (const DrawPlan::RangeUse& use : plan.ranges) {
        if (use.write) {
            pass_buffer_writes = true;
            pass_shader_writes = true;
            if (use.redirected) {
                host->HostNoteShadowedWrite(*use.pool, use.offset, use.size);
            } else {
                host->HostNotePoolWrite(*use.pool, use.offset, use.size);
            }
        }
    }
    if (plan.image_writes) {
        pass_shader_writes = true;
    }
    if (plan.raw_global_writes) {
        pass_buffer_writes = true;
        pass_shader_writes = true;
        if (MirrorRawStats::Enabled()) [[unlikely]] {
            u64 key = 0;
            for (u32 stage = 0; stage < VC::ShaderStageCount && stage < BIND_STAGES; ++stage) {
                if (const auto it = resources.program_hashes.find(stages[stage].program_serial);
                    stages[stage].program_serial != 0 && it != resources.program_hashes.end()) {
                    key = key * 0x9E3779B97F4A7C15ull + it->second[stage] + stage;
                }
            }
            MirrorRawStats::raw_program_hint = key;
            MirrorRawStats::raw_through_hint = plan.raw_stores_written_through;
        }
        host->HostNoteRawGlobalWrite();
        // The raw table reaches the guest bytes of a read-only mirror's pool: the pages it holds
        // may be stale from this draw on, unless the stores also wrote the mirror (the read-only
        // mirror table the draw was given).
        impl.MirrorInvalidateReadOnly(plan.raw_stores_written_through);
    }
    return true;
}

void DrawContext::FinishImages(DrawPlan& plan) {
    const u64 seq = host->HostFlight().seq;
    for (const DrawPlan::ImageBinding& binding : plan.bindings) {
        VkDescriptorImageInfo& info = scratch_images[binding.index];
        const Storage& storage = *binding.texture->storage;
        ViewKey key = binding.key;
        if (!binding.is_image && storage.host.bc_standin &&
            !ViewsBcStandin(key.format, storage.host.format)) {
            // Preparing the upload can replace the backing after this descriptor was planned.
            key.format = StandinViewFormat(binding.texture->host, storage.host);
            key.swizzle = PackSwizzle(ComposeStandinSwizzle(TextureSwizzle(*binding.texture),
                                                          BcStandinOf(storage.host)));
        }
        const VkImageView view = storage.image && key.format != VK_FORMAT_UNDEFINED
                                     ? resources.GetView(*binding.texture, key)
                                     : VK_NULL_HANDLE;
        if (view) {
            info.imageView = view;
            // Two uses of one image in different layouts merge to GENERAL (DrawPlan::UseImage):
            // every descriptor of the image names the layout it is in.
            info.imageLayout = plan.LayoutOf(&storage, info.imageLayout);
            if (!binding.scratch && storage.scale_owner == nullptr) {
                impl.NoteUse(binding.texture->serial, seq);
            }
            continue;
        }
        ++counters.descriptors_unsupported;
        NoteFallback(plan.graphics, DescReason::TextureNoView);
        info.imageView = binding.is_image ? VK_NULL_HANDLE : resources.DummyView(binding.dummy_type);
        info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
}

bool DrawContext::PushPlan(PipelineBase& pipe, DrawPlan& plan, VkPipelineBindPoint bind_point) {
    namespace Phases = ReplayPhases;
    Phases::Scope images_phase{Phases::Phase::FinishImages};
    FinishImages(plan);
    images_phase.Stop();
    // Texture pool lookups read set 1, bound after set 0 with the same layout (which leaves set 0
    // bound); bound with every draw, as the set changes when the marked elements do.
    VkDescriptorSet pool_set = VK_NULL_HANDLE;
    if (pipe.descriptors.UsesTexturePool() && pipe.layout) {
        const Phases::Scope pool_phase{Phases::Phase::TexturePool};
        pool_set = FinishTexturePool(plan);
        if (pool_set == VK_NULL_HANDLE) {
            ++counters.descriptors_unsupported;
            host->HostUnsupported("Draw", "no texture pool descriptor set is free to write");
            return false;
        }
    }
    Phases::Scope push_phase{Phases::Phase::PushSetZero};
    if (!PushSetZero(pipe, plan, bind_point)) {
        return false;
    }
    push_phase.Stop();
    if (pool_set != VK_NULL_HANDLE) {
        const Phases::Scope pool_phase{Phases::Phase::TexturePool};
        Phases::Count(Phases::Counter::PoolSetBinds);
        host->HostCmd().BindDescriptorSets(bind_point, *pipe.layout,
                                           Shader::TEXTURE_POOL_DESCRIPTOR_SET,
                                           std::span{&pool_set, 1}, {});
    }
    return true;
}

bool DrawContext::DescWhyEnabled() {
    // EDEN_NVN_DESC_WHY=1 (with EDEN_NVN_REPLAY_PHASES=1): per frame, why graphics draws push
    // their set 0 again (the why-* counters of the replay phases line).
    static const bool enabled = [] {
        const char* env = std::getenv("EDEN_NVN_DESC_WHY");
        return env != nullptr && env[0] == '1';
    }();
    return enabled && ReplayPhases::Enabled();
}

void DrawContext::DescWhyNote(const PipelineBase& pipe, bool comparable) {
    using C = ReplayPhases::Counter;
    // What each buffer element of the writes is (BuildDescriptors' order), and what fed it.
    struct Last {
        std::vector<PassBoundState::WriteSig> writes;
        std::vector<VkDescriptorBufferInfo> buffers;
        std::vector<PassBoundState::ImageSig> images;
        std::vector<u64> inputs;
        std::vector<u8> roles;
    };
    static Last last;          // the last push
    static VkPipelineLayout last_layout = VK_NULL_HANDLE;
    static std::unordered_map<VkPipelineLayout, Last> by_layout;
    enum Role : u8 { Uniform, Storage, Driver, Handle, Other };
    Last now;
    now.writes = scratch_write_sigs;
    now.buffers = scratch_buffers;
    now.images = scratch_image_sigs;
    for (const VC::DescriptorBinding& binding : pipe.descriptors.bindings) {
        const u32 stage = static_cast<u32>(binding.stage);
        if (binding.kind == VC::DescriptorKind::UniformBuffer) {
            for (u32 i = 0; i < binding.count; ++i) {
                switch (binding.role) {
                case VC::DescriptorRole::DriverBank:
                    now.roles.push_back(Driver);
                    now.inputs.push_back(storage_gen[stage] * 31 + push_gen[0]);
                    break;
                case VC::DescriptorRole::HandleTable:
                    now.roles.push_back(Handle);
                    now.inputs.push_back(handle_gen[stage]);
                    break;
                case VC::DescriptorRole::ProgramConstants:
                    now.roles.push_back(Other);
                    now.inputs.push_back(0);
                    break;
                default: {
                    const u32 slot = binding.slot + i;
                    const BufferBinding b = slot < stages[stage].uniform.size()
                                                ? stages[stage].uniform[slot]
                                                : BufferBinding{};
                    now.roles.push_back(slot == VC::PushConstantSlot && (b.address == 0 || b.size == 0)
                                            ? Other
                                            : Uniform);
                    now.inputs.push_back(b.address ^ (b.size << 48));
                    break;
                }
                }
            }
        } else if (binding.kind == VC::DescriptorKind::StorageBuffer) {
            for (u32 i = 0; i < binding.count; ++i) {
                now.roles.push_back(Storage);
                now.inputs.push_back(0);
            }
        }
    }
    const auto same_buffers = [](const std::vector<VkDescriptorBufferInfo>& a,
                                 const std::vector<VkDescriptorBufferInfo>& b) {
        return a.size() == b.size() &&
               (a.empty() ||
                std::memcmp(a.data(), b.data(), a.size() * sizeof(VkDescriptorBufferInfo)) == 0);
    };
    const VkPipelineLayout layout = *pipe.layout;
    if (const auto it = by_layout.find(layout); it != by_layout.end()) {
        if (it->second.writes == now.writes && same_buffers(it->second.buffers, now.buffers) &&
            it->second.images == now.images) {
            ReplayPhases::Count(C::SameLayoutLast);
        }
    }
    const bool same_all = comparable && last_layout == layout && last.writes == now.writes &&
                          same_buffers(last.buffers, now.buffers) && last.images == now.images;
    if (!comparable) {
        ReplayPhases::Count(C::WhyTexel);
    } else if (same_all) {
        if (!bound_state.HasDescriptors()) {
            ReplayPhases::Count(C::WhyFirst); // (else: elided)
        }
    } else if (last_layout != layout) {
        ReplayPhases::Count(C::WhyLayout);
    } else if (last.writes != now.writes) {
        ReplayPhases::Count(C::WhyWrites);
    } else if (!same_buffers(last.buffers, now.buffers)) {
        // The first differing element's role decides.
        C reason = C::WhyOtherBuf;
        const size_t n = (std::min)(now.buffers.size(), last.buffers.size());
        for (size_t i = 0; i < n; ++i) {
            if (std::memcmp(&now.buffers[i], &last.buffers[i], sizeof(VkDescriptorBufferInfo)) ==
                0) {
                continue;
            }
            const u8 role = i < now.roles.size() ? now.roles[i] : Other;
            const bool input_same = i < now.inputs.size() && i < last.inputs.size() &&
                                    now.inputs[i] == last.inputs[i];
            reason = role == Uniform  ? (input_same ? C::WhyUniformCopy : C::WhyUniformAddr)
                     : role == Storage ? C::WhyStorage
                     : role == Driver  ? C::WhyDriverBank
                     : role == Handle  ? C::WhyHandleBank
                                       : C::WhyOtherBuf;
            break;
        }
        ReplayPhases::Count(reason);
    } else {
        ReplayPhases::Count(C::WhyImages);
    }
    if (by_layout.size() > 4096) {
        by_layout.clear();
    }
    by_layout[layout] = now;
    last = std::move(now);
    last_layout = layout;
}

bool DrawContext::PushSetZero(PipelineBase& pipe, DrawPlan& plan, VkPipelineBindPoint bind_point) {
    vk::CommandBuffer cmd = host->HostCmd();
    if (cs_mode == CostSplit::Mode::NoBind && bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS &&
        pipe.layout) [[unlikely]] {
        // The pass's first class draw pushed for this layout: its descriptors and constants stay.
        if (cs_draw_index > 0 && *pipe.layout == cs_pushed_layout) {
            return true;
        }
        cs_pushed_layout = *pipe.layout;
    }
    // Inside an open pass a draw skips what the pass has recorded already (nvn_pass_state.h).
    const bool track = bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS && pass_open &&
                       !Debug::Get().no_state_elide;
    // Resolution scaling: which of the draw's textures and images are twins (all zero, with a down
    // factor of 1, in a guest-sized pass: the zeros and 1.0 the replay always pushed before), and
    // the factor from a scaled pass's pixels to the game's (what gl_FragCoord is multiplied by).
    static_assert(Rescale::PUSH_WORDS == 6);
    PassBoundState::PushWords pushed;
    pushed.words = plan.rescale_words.Get();
    if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS && targets_scaled) {
        pushed.down_factor = target_scale.DownFactor();
    }
    if (pipe.descriptors.UsesPushConstants() && pipe.layout &&
        track && bound_state.TakePushConstants(pipe.descriptors.uses_render_area, pushed)) {
        ++counters.elided_push_constants;
    } else if (pipe.descriptors.UsesPushConstants() && pipe.layout) {
        using namespace Shader::Backend::SPIRV;
        const VkShaderStageFlags stage_flags = pipe.push_constant_stages;
        cmd.PushConstants(*pipe.layout, stage_flags, RESCALING_LAYOUT_WORDS_OFFSET,
                          sizeof(pushed.words), pushed.words.data());
        cmd.PushConstants(*pipe.layout, stage_flags, RESCALING_LAYOUT_DOWN_FACTOR_OFFSET,
                          sizeof(pushed.down_factor), &pushed.down_factor);
        if (pipe.descriptors.uses_render_area) {
            const std::array<f32, 4> area{static_cast<f32>(framebuffer_extent.width),
                                          static_cast<f32>(framebuffer_extent.height), 0.0f, 0.0f};
            cmd.PushConstants(*pipe.layout, stage_flags, RENDERAREA_LAYOUT_OFFSET, sizeof(area),
                              area.data());
        }
    }
    if (!scratch_texel.empty()) {
        FinishTexelBuffers(bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS);
    }
    if (scratch_writes.empty() || !pipe.set_layout) {
        return true;
    }
    if (!track && bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS && DescWhyEnabled()) [[unlikely]] {
        ReplayPhases::Count(ReplayPhases::Counter::WhyUntracked);
    }
    if (track) {
        bool comparable = true;
        scratch_write_sigs.clear();
        for (const VkWriteDescriptorSet& write : scratch_writes) {
            comparable &= write.pTexelBufferView == nullptr;
            scratch_write_sigs.push_back(
                {write.dstBinding, static_cast<u32>(write.descriptorType), write.descriptorCount});
        }
        scratch_image_sigs.clear();
        for (const VkDescriptorImageInfo& info : scratch_images) {
            scratch_image_sigs.push_back({info.sampler, info.imageView, info.imageLayout});
        }
        if (DescWhyEnabled()) [[unlikely]] {
            DescWhyNote(pipe, comparable);
        }
        if (!comparable) {
            bound_state.ForgetDescriptors();
        } else if (bound_state.TakeDescriptors(*pipe.layout, scratch_write_sigs, scratch_buffers,
                                               scratch_image_sigs)) {
            ++counters.elided_descriptors;
            ReplayPhases::Count(ReplayPhases::Counter::DescriptorElided);
            return true;
        }
    }
    if (pipe.push_descriptors) {
        ReplayPhases::Count(ReplayPhases::Counter::PushDescriptors);
        cmd.PushDescriptorSetKHR(bind_point, *pipe.layout, 0, scratch_writes);
        return true;
    }
    // An allocated set, kept alive by the submission.
    const VkDescriptorSet set = AllocateSet(*pipe.set_layout);
    if (!set) {
        bound_state.ForgetDescriptors();
        host->HostFailed("Draw", "descriptor set allocation failed");
        return false;
    }
    for (VkWriteDescriptorSet& write : scratch_writes) {
        write.dstSet = set;
    }
    impl.dld.vkUpdateDescriptorSets(impl.logical, static_cast<u32>(scratch_writes.size()),
                                    scratch_writes.data(), 0, nullptr);
    cmd.BindDescriptorSets(bind_point, *pipe.layout, 0, std::span{&set, 1}, {});
    return true;
}

void DrawContext::FinishTexelBuffers(bool graphics) {
    static const VkDeviceSize alignment =
        impl.device.GetPhysical().GetProperties().limits.minTexelBufferOffsetAlignment;
    constexpr size_t MAX_CACHED_VIEWS = 8192;
    const u64 generation = impl.pool_generation.load(std::memory_order_acquire);
    if (!texel_views || texel_views_generation != generation ||
        texel_view_cache.size() > MAX_CACHED_VIEWS) {
        if (texel_views && !texel_views->empty()) {
            impl.retired.push_back({host->HostFlight().seq,
                                    [views = std::move(texel_views)]() mutable { views->clear(); }});
        }
        texel_views = std::make_shared<std::vector<vk::BufferView>>();
        texel_view_cache.clear();
        texel_views_generation = generation;
    }
    scratch_texel_views.assign(scratch_texel_formats.size(), VK_NULL_HANDLE);
    // Last first: dropping a write moves the ones after it.
    for (size_t r = scratch_texel.size(); r-- > 0;) {
        const TexelRequest request = scratch_texel[r];
        VkWriteDescriptorSet& write = scratch_writes[request.write];
        const bool storage_texel = write.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        bool made = true;
        for (u32 i = 0; i < request.count && made; ++i) {
            const auto& [info_index, format] = scratch_texel_formats[request.first + i];
            const VkDescriptorBufferInfo& info = scratch_buffers[info_index];
            made = info.buffer != VK_NULL_HANDLE && info.offset % alignment == 0 &&
                   impl.device.IsFormatSupported(format,
                                                 storage_texel
                                                     ? VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT
                                                     : VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT,
                                                 FormatType::Buffer);
            if (!made) {
                static std::atomic<u32> logged{};
                if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                    LOG_WARNING(Render_Vulkan,
                                "[nvn] texture buffer not bound: format {} offset {:#x} size {:#x} "
                                "(offset alignment {}, {} texel buffer)",
                                static_cast<int>(format), info.offset, info.range, alignment,
                                storage_texel ? "storage" : "uniform");
                }
                break;
            }
            const TexelViewKey view_key{info.buffer, info.offset, info.range, format};
            if (const auto cached = texel_view_cache.find(view_key);
                cached != texel_view_cache.end()) {
                scratch_texel_views[request.first + i] = cached->second;
                continue;
            }
            try {
                texel_views->push_back(impl.device.GetLogical().CreateBufferView({
                    .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .buffer = info.buffer,
                    .format = format,
                    .offset = info.offset,
                    .range = info.range,
                }));
                scratch_texel_views[request.first + i] = *texel_views->back();
                texel_view_cache.emplace(view_key, *texel_views->back());
            } catch (const vk::Exception&) {
                made = false;
            }
        }
        if (made) {
            write.pTexelBufferView = &scratch_texel_views[request.first];
        } else {
            ++counters.descriptors_unsupported;
            NoteFallback(graphics, DescReason::TexelBuffer, {});
            scratch_writes.erase(scratch_writes.begin() + request.write);
        }
    }
    scratch_texel.clear();
}

VkDescriptorSet DrawContext::AllocateSet(VkDescriptorSetLayout layout) {
    constexpr u32 SETS_PER_POOL = 256;
    if (!set_pool || set_pool_used >= SETS_PER_POOL) {
        const std::array<VkDescriptorPoolSize, 6> sizes{{
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, SETS_PER_POOL * 24},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, SETS_PER_POOL * 16},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, SETS_PER_POOL * 48},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, SETS_PER_POOL * 8},
            {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, SETS_PER_POOL * 4},
            {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, SETS_PER_POOL * 4},
        }};
        try {
            set_pool = std::make_shared<vk::DescriptorPool>(impl.device.GetLogical().CreateDescriptorPool({
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .maxSets = SETS_PER_POOL,
                .poolSizeCount = static_cast<u32>(sizes.size()),
                .pPoolSizes = sizes.data(),
            }));
        } catch (const vk::Exception& exception) {
            LOG_ERROR(Render_Vulkan, "[nvn] descriptor pool creation failed: {}", exception.what());
            set_pool.reset();
            return VK_NULL_HANDLE;
        }
        host->HostFlight().keepalive.push_back(set_pool);
        set_pool_used = 0;
    }
    const VkDescriptorSetAllocateInfo info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .pNext = nullptr,
        .descriptorPool = **set_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &layout,
    };
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (impl.dld.vkAllocateDescriptorSets(impl.logical, &info, &set) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    ++set_pool_used;
    return set;
}

bool DrawContext::BindDescriptors(PipelineBase& pipe, VkPipelineBindPoint bind_point) {
    // Dispatches run outside render passes.
    EndPass(BreakCause::Dispatch);
    DrawPlan& plan = draw_plan;
    plan.Clear();
    plan.ranges.insert(plan.ranges.end(), extra_uses.begin(), extra_uses.end());
    extra_uses.clear();
    if (!BuildDescriptors(pipe, plan, bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS)) {
        return false;
    }
    if (!PrepareOutsidePass(plan)) {
        return false;
    }
    return PushPlan(pipe, plan, bind_point);
}

} // namespace Vulkan::Nvn
