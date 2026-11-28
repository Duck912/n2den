// SPDX-FileCopyrightText: Copyright 2026 n2den contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// AMD FSR 3.1 frame generation on the NVN-HLE sink's command buffers (nvn_fsr3_fi.h).
//
// Provenance: the passes, their bindings, the internal images (formats and sizes), the constant
// blocks and how their fields are filled, the clears and the reset rules follow AMD's
// ffx_frameinterpolation.cpp and ffx_opticalflow.cpp (FidelityFX SDK v1.1.4, MIT; the binding
// numbers and the constant layouts are taken from the pass files and the *_callbacks_glsl.h headers
// in externals/FidelityFX-SDK, which are authoritative). How the passes are driven from a present
// path follows Longshot's gpu/vk/vk_fsr3fi.cpp (GPL-3.0): an own copy of the previous colour made
// at the end of each present, the reconstruct-and-dilate pass run here (no FSR upscaler is needed),
// the flow grid rounded up, a reset making no frame but still running the setup and keeping the
// history. Longshot's own shader patches (other multipliers, HUD handling) are not used: these are
// AMD's unpatched passes, one made frame at the midpoint (t = 0.5). The host code is this
// repository's, in the style of nvn_fsr3.cpp.

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numbers>
#include <set>
#include <span>
#include <string>
#include <utility>

#include "common/alignment.h"
#include "common/logging.h"
#include "common/settings.h"
#include "video_core/host_shaders/fsr3_fi_disocclusion_mask_comp_spv.h"
#include "video_core/host_shaders/fsr3_fi_disocclusion_mask_zfwd_comp_spv.h"
#include "video_core/host_shaders/fsr3_fi_game_motion_vector_field_comp_spv.h"
#include "video_core/host_shaders/fsr3_fi_game_vector_field_inpainting_pyramid_comp_spv.h"
#include "video_core/host_shaders/fsr3_fi_inpainting_comp_spv.h"
#include "video_core/host_shaders/fsr3_fi_inpainting_pyramid_comp_spv.h"
#include "video_core/host_shaders/fsr3_fi_interpolate_comp_spv.h"
#include "video_core/host_shaders/fsr3_fi_optical_flow_vector_field_comp_spv.h"
#include "video_core/host_shaders/fsr3_fi_reconstruct_and_dilate_comp_spv.h"
#include "video_core/host_shaders/fsr3_fi_reconstruct_and_dilate_zfwd_comp_spv.h"
#include "video_core/host_shaders/fsr3_fi_reconstruct_previous_depth_comp_spv.h"
#include "video_core/host_shaders/fsr3_fi_reconstruct_previous_depth_zfwd_comp_spv.h"
#include "video_core/host_shaders/fsr3_fi_setup_comp_spv.h"
#include "video_core/host_shaders/fsr3_of_compute_optical_flow_v5_comp_spv.h"
#include "video_core/host_shaders/fsr3_of_compute_scd_divergence_comp_spv.h"
#include "video_core/host_shaders/fsr3_of_filter_optical_flow_v5_comp_spv.h"
#include "video_core/host_shaders/fsr3_of_generate_scd_histogram_comp_spv.h"
#include "video_core/host_shaders/fsr3_of_luminance_pyramid_comp_spv.h"
#include "video_core/host_shaders/fsr3_of_prepare_luma_comp_spv.h"
#include "video_core/host_shaders/fsr3_of_scale_optical_flow_v5_comp_spv.h"
#include "video_core/host_shaders/nvn_fsr3_fi_copy_comp_spv.h"
#include "video_core/host_shaders/nvn_fsr3_fi_debug_comp_spv.h"
#include "video_core/host_shaders/nvn_fsr3_fi_finish_comp_spv.h"
#include "video_core/host_shaders/nvn_fsr3_fi_probe_comp_spv.h"
#include "video_core/renderer_vulkan/nvn/nvn_fsr3_fi.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace Vulkan::Nvn {

namespace {

// cbFI in ffx_frameinterpolation_callbacks_glsl.h (std140; the SDK's FrameInterpolationConstants).
struct FiConstants {
    std::array<s32, 2> render_size;
    std::array<s32, 2> display_size;
    std::array<f32, 2> display_size_rcp;
    f32 camera_near;
    f32 camera_far;
    std::array<s32, 2> upscaler_target_size;
    s32 mode;
    s32 reset;
    std::array<f32, 4> device_to_view_depth;
    f32 delta_time;
    s32 hudless_attached_factor;
    std::array<s32, 2> distortion_field_size;
    std::array<f32, 2> optical_flow_scale;
    s32 optical_flow_block_size;
    u32 dispatch_flags;
    std::array<s32, 2> max_render_size;
    s32 optical_flow_half_res_mode;
    s32 num_instances;
    std::array<s32, 2> interpolation_rect_base;
    std::array<s32, 2> interpolation_rect_size;
    std::array<f32, 3> debug_bar_color;
    u32 back_buffer_transfer_function;
    std::array<f32, 2> min_max_luminance;
    f32 tan_half_fov;
    s32 pad1;
    std::array<f32, 2> jitter;
    std::array<f32, 2> motion_vector_scale;
};
static_assert(sizeof(FiConstants) == 176);
static_assert(offsetof(FiConstants, device_to_view_depth) == 48);
static_assert(offsetof(FiConstants, interpolation_rect_base) == 112);
static_assert(offsetof(FiConstants, debug_bar_color) == 128);
static_assert(offsetof(FiConstants, back_buffer_transfer_function) == 140);
static_assert(offsetof(FiConstants, min_max_luminance) == 144);
static_assert(offsetof(FiConstants, jitter) == 160);

// cbInpaintingPyramid (both inpainting pyramid passes).
struct PyramidConstants {
    u32 mips;
    u32 num_work_groups;
    std::array<u32, 2> work_group_offset;
};
static_assert(sizeof(PyramidConstants) == 16);

// cbOF in ffx_opticalflow_callbacks_glsl.h (the SDK's OpticalflowConstants).
struct OfConstants {
    std::array<s32, 2> input_luma_resolution;
    u32 pyramid_level;
    u32 pyramid_level_count;
    u32 frame_index;
    u32 back_buffer_transfer_function;
    std::array<f32, 2> min_max_luminance;
};
static_assert(sizeof(OfConstants) == 32);

// cbOF_SPD: the luminance pyramid reads only the work group count (its mip count is fixed at six
// in the shader).
struct OfSpdConstants {
    u32 mips;
    u32 num_work_groups;
    std::array<u32, 2> work_group_offset;
    u32 num_work_groups_pyramid;
    std::array<u32, 3> pad;
};
static_assert(sizeof(OfSpdConstants) == 32);

// nvn_fsr3_fi_copy.comp's push constants.
struct CopyConstants {
    std::array<s32, 2> offset;
    std::array<u32, 2> size;
};

enum class Kind : u8 { Texture, Image, Uniform, Storage };

/// One descriptor at the binding number its pass file gives it. The numbers are not indices:
/// three passes leave gaps where the SDK's HLSL has a resource the GLSL does not declare.
struct Bind {
    u32 binding;
    Kind kind;
};

constexpr Kind T = Kind::Texture;
constexpr Kind I = Kind::Image;
constexpr Kind U = Kind::Uniform;
constexpr Kind B = Kind::Storage;

// Optical flow (FFX_OPTICALFLOW_BIND_*): no samplers, every read is a texelFetch.
constexpr std::array OF_PREPARE_LUMA{Bind{0, T}, Bind{1, I}, Bind{2, U}};
constexpr std::array OF_LUMINANCE_PYRAMID{Bind{0, I}, Bind{1, I}, Bind{2, I}, Bind{3, I},
                                          Bind{4, I}, Bind{5, I}, Bind{6, I}, Bind{7, U},
                                          Bind{8, U}};
constexpr std::array OF_SCD_HISTOGRAM{Bind{0, T}, Bind{1, I}, Bind{2, U}};
constexpr std::array OF_SCD_DIVERGENCE{Bind{0, I}, Bind{1, I}, Bind{2, I}, Bind{3, I},
                                       Bind{4, U}};
constexpr std::array OF_SEARCH{Bind{0, T}, Bind{1, T}, Bind{2, I}, Bind{3, I}, Bind{4, U}};
constexpr std::array OF_FILTER{Bind{0, T}, Bind{1, I}, Bind{2, U}};
constexpr std::array OF_SCALE{Bind{0, T}, Bind{1, T}, Bind{2, T}, Bind{3, I}, Bind{4, I},
                              Bind{5, U}};

// Frame interpolation (FFX_FRAMEINTERPOLATION_BIND_*): each also declares the linear clamp
// sampler at binding 1000 (an immutable sampler in the set layout).
constexpr std::array FI_RECONSTRUCT_AND_DILATE{Bind{0, T}, Bind{1, T}, Bind{2, I},
                                               Bind{3, I}, Bind{4, I}, Bind{5, U}};
constexpr std::array FI_SETUP{Bind{0, T}, Bind{1, I}, Bind{2, I}, Bind{3, I},
                              Bind{4, I}, Bind{5, I}, Bind{6, B}, Bind{7, U}};
constexpr std::array FI_RECONSTRUCT_PREVIOUS_DEPTH{Bind{0, T}, Bind{1, T}, Bind{2, T},
                                                   Bind{3, T}, Bind{4, I}, Bind{5, U}};
constexpr std::array FI_GAME_MOTION_VECTOR_FIELD{Bind{0, T}, Bind{1, T}, Bind{2, T}, Bind{3, T},
                                                 Bind{4, T}, Bind{5, I}, Bind{6, I}, Bind{7, U}};
// The game vector field's pyramid: the two fields, the counters, thirteen mip levels, cbFI and
// cbInpaintingPyramid.
constexpr std::array FI_GAME_VECTOR_FIELD_PYRAMID{
    Bind{0, T},  Bind{1, T},  Bind{2, B},  Bind{3, I},  Bind{4, I},  Bind{5, I},
    Bind{6, I},  Bind{7, I},  Bind{8, I},  Bind{9, I},  Bind{10, I}, Bind{11, I},
    Bind{12, I}, Bind{13, I}, Bind{14, I}, Bind{15, I}, Bind{16, U}, Bind{17, U}};
// Binding 5 (the SDK's optical flow debug view) is not declared by the GLSL.
constexpr std::array FI_OPTICAL_FLOW_VECTOR_FIELD{Bind{0, T}, Bind{1, T}, Bind{2, T},
                                                  Bind{3, T}, Bind{4, T}, Bind{6, I},
                                                  Bind{7, I}, Bind{8, U}};
constexpr std::array FI_DISOCCLUSION_MASK{Bind{0, T}, Bind{1, T}, Bind{2, T},
                                          Bind{3, T}, Bind{4, T}, Bind{5, T},
                                          Bind{6, T}, Bind{7, I}, Bind{8, U}};
constexpr std::array FI_INTERPOLATE{Bind{0, T}, Bind{1, T}, Bind{2, T}, Bind{3, T},
                                    Bind{4, T}, Bind{5, T}, Bind{6, T}, Bind{7, T},
                                    Bind{8, B}, Bind{9, I}, Bind{10, U}};
constexpr std::array FI_INPAINTING_PYRAMID{
    Bind{0, T},  Bind{1, B},  Bind{2, I},  Bind{3, I},  Bind{4, I},  Bind{5, I},
    Bind{6, I},  Bind{7, I},  Bind{8, I},  Bind{9, I},  Bind{10, I}, Bind{11, I},
    Bind{12, I}, Bind{13, I}, Bind{14, I}, Bind{15, U}, Bind{16, U}};
// Bindings 4 to 6 (the SDK's HLSL inpainting mask and UI inputs) are not declared by the GLSL:
// binding 2 is the presented frame ("present backbuffer"), 3 the interpolation source.
constexpr std::array FI_INPAINTING{Bind{0, T}, Bind{1, T}, Bind{2, T}, Bind{3, T},
                                   Bind{7, I}, Bind{8, U}};
// nvn_fsr3_fi_copy.comp.
constexpr std::array COPY{Bind{0, T}, Bind{1, I}};
// nvn_fsr3_fi_finish.comp.
constexpr std::array FINISH{Bind{0, I}};
// nvn_fsr3_fi_debug.comp.
constexpr std::array DEBUG_DRAW{Bind{0, T}, Bind{1, I}, Bind{2, T}, Bind{3, T}};

enum PassId : size_t {
    PassOfPrepareLuma,
    PassOfLuminancePyramid,
    PassOfScdHistogram,
    PassOfScdDivergence,
    PassOfSearch,
    PassOfFilter,
    PassOfScale,
    PassFiReconstructAndDilate,
    PassFiReconstructAndDilateZfwd,
    PassFiSetup,
    PassFiReconstructPreviousDepth,
    PassFiReconstructPreviousDepthZfwd,
    PassFiGameMotionVectorField,
    PassFiGameVectorFieldPyramid,
    PassFiOpticalFlowVectorField,
    PassFiDisocclusionMask,
    PassFiDisocclusionMaskZfwd,
    PassFiInterpolate,
    PassFiInpaintingPyramid,
    PassFiInpainting,
    PassCopy,
    PassFinish,
    PassDebugDraw,
    PassProbe, ///< nvn_fsr3_fi_probe.comp: the interpolation pass's bindings
    PassCount,
};

/// The push constant range of the passes that take push constants (the largest block is
/// nvn_fsr3_fi_debug.comp's).
constexpr u32 PUSH_CONSTANTS_SIZE = 32;

// nvn_fsr3_fi_debug.comp's push constants.
struct DebugDrawConstants {
    std::array<s32, 2> offset;
    std::array<u32, 2> size;
    s32 level;
    /// 0: colour; 1: alpha as grey; 2: red as grey, sqrt(r * scale); 3: an R32_UINT image of
    /// float bits as grey, sqrt(v * scale); 4: red / green, rg * scale + bias; 5: FSR's packed
    /// motion vector field, 0.5 + v * scale, invalid entries blue
    s32 mode;
    f32 scale;
    f32 bias;
};
static_assert(sizeof(DebugDrawConstants) == PUSH_CONSTANTS_SIZE);

enum DebugMode : s32 {
    DebugColor = 0,
    DebugAlpha = 1,
    DebugRedSqrt = 2,
    DebugUintFloatSqrt = 3,
    DebugRedGreen = 4,
    DebugVectorField = 5,
};

/// The format the passes write the made frame in (the interpolation and inpainting passes access
/// it as a storage image without a format qualifier, which every device reads and writes for
/// RGBA16F); the output in the presented format is blitted from it.
constexpr VkFormat WORK_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;

/// EDEN_NVN_FG_DEBUG (read once): "mosaic" overwrites each made frame with a 2x2 mosaic (top left
/// this present's colour, top right the previous colour the interval starts from, bottom left the
/// interpolation pass's output before the inpainting, bottom right the final frame); "mosaic2"
/// with another (top left the interpolation pass's alpha, the inpainting weight, as grey; top
/// right the inpainting pyramid's mip 0; bottom left its alpha, mip 0 and mip 3 side by side;
/// bottom right the final frame; NaN / infinity magenta); "mosaic3" with the scene side (top left
/// the dilated depth; top right the made frame's estimated depth and the reconstructed previous
/// depth; bottom left the disocclusion mask; bottom right the game motion vector field and the
/// dilated motion vectors); "source" copies this present's colour into the output and returns
/// true for every present (the caller's copy path alone); "probe" shows the interpolation pass's
/// own decisions (nvn_fsr3_fi_probe.comp: the disocclusion factors, the vectors' outside flags,
/// the vectors, the colour samples' weights and the inpainting weight). Every debug view also logs
/// the constants of every 60th Generate call.
enum class DebugView : u8 { None, Mosaic, Mosaic2, Mosaic3, Probe, Source };

[[nodiscard]] DebugView Debug() {
    static const DebugView value = [] {
        const char* const text = std::getenv("EDEN_NVN_FG_DEBUG");
        if (text == nullptr || text[0] == '\0') {
            return DebugView::None;
        }
        const std::string name{text};
        const DebugView view = name == "mosaic"    ? DebugView::Mosaic
                               : name == "mosaic2" ? DebugView::Mosaic2
                               : name == "mosaic3" ? DebugView::Mosaic3
                               : name == "probe"   ? DebugView::Probe
                               : name == "source"  ? DebugView::Source
                                                   : DebugView::None;
        LOG_INFO(Render_Vulkan, "[nvn] fsr3 fg: EDEN_NVN_FG_DEBUG={}: {}", text,
                 view == DebugView::Mosaic    ? "made frames are a 2x2 mosaic of the stages"
                 : view == DebugView::Mosaic2 ? "made frames are a 2x2 mosaic of the inpainting"
                 : view == DebugView::Mosaic3 ? "made frames are a 2x2 mosaic of the scene side"
                 : view == DebugView::Probe   ? "made frames show the interpolation's decisions"
                 : view == DebugView::Source  ? "the output is this present's colour, always"
                                              : "unknown value, ignored");
        return view;
    }();
    return value;
}

/// The widest pass's push descriptor count: the game vector field pyramid's eighteen descriptors
/// and the sampler.
constexpr u32 MAX_PUSH_DESCRIPTORS = 19;
constexpr u32 OF_LEVELS = 7;       ///< advancedAlgorithmIterations in ffx_opticalflow.cpp
constexpr u32 OF_BLOCK_SIZE = 8;   ///< opticalFlowBlockSize
constexpr u32 PYRAMID_MIPS = 13;   ///< the mip images both inpainting pyramid passes declare
constexpr u32 SCD_HISTOGRAM_WIDTH = 256 * 3 * 3; ///< 256 bins, 3x3 strata
constexpr VkDeviceSize COUNTERS_BYTES = 16; ///< COUNTER_SPD and the frame index since the reset
constexpr u64 STATISTICS_PERIOD = 600;

// The depth-to-view-space conversion without the scene's camera: nvn_fsr3.cpp's typical planes and
// vertical field of view.
constexpr f32 CAMERA_NEAR = 0.1f;
constexpr f32 CAMERA_FAR = 1000.0f;
constexpr f32 CAMERA_FOV = 60.0f * std::numbers::pi_v<f32> / 180.0f;

constexpr VkImageSubresourceRange ALL_LEVELS{
    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
    .baseMipLevel = 0,
    .levelCount = VK_REMAINING_MIP_LEVELS,
    .baseArrayLayer = 0,
    .layerCount = 1,
};

constexpr VkImageUsageFlags INTERNAL_USAGE =
    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

constexpr VkMemoryBarrier MemoryBarrier(VkAccessFlags src, VkAccessFlags dst) {
    return VkMemoryBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = src,
        .dstAccessMask = dst,
    };
}

/// Why a present made no frame (the statistics line).
enum Reason : size_t {
    ReasonMade,
    ReasonNotPrepared,
    ReasonReset,
    ReasonFirstFrame,
    ReasonSizeChange,
    ReasonPresentGap,
    ReasonUnusable, ///< a colour the passes cannot take (logged once)
    ReasonCount,
};

void LogOnce(std::string line) {
    static std::mutex mutex;
    static std::set<std::string> logged;
    const std::scoped_lock lock{mutex};
    if (logged.insert(line).second) {
        LOG_WARNING(Render_Vulkan, "[nvn] fsr3 fg: {}", line);
    }
}

struct Registry {
    std::mutex mutex;
    std::vector<std::pair<const MemoryAllocator*, std::weak_ptr<SinkFsr3Fi>>> instances;
};

Registry& Instances() {
    static Registry registry;
    return registry;
}

/// What the compiled passes need: push descriptors (19 in the widest pass), storage images in
/// formats outside the mandatory set, the frame read and written through a storage image without a
/// format (the SDK leaves the back buffer's format to the application), and the subgroup
/// operations the flow search (arithmetic) and the single-pass downsamplers (quad) use.
[[nodiscard]] bool DeviceSupported(const Device& device) {
    if (!device.IsKhrPushDescriptorSupported() ||
        device.MaxPushDescriptors() < MAX_PUSH_DESCRIPTORS ||
        !device.IsStorageImageExtendedFormatsSupported() ||
        !device.IsFormatlessImageLoadSupported()) {
        return false;
    }
    constexpr VkSubgroupFeatureFlagBits subgroup_features[]{
        VK_SUBGROUP_FEATURE_BASIC_BIT, VK_SUBGROUP_FEATURE_ARITHMETIC_BIT,
        VK_SUBGROUP_FEATURE_QUAD_BIT};
    for (const VkSubgroupFeatureFlagBits feature : subgroup_features) {
        if (!device.IsSubgroupFeatureSupported(feature)) {
            return false;
        }
    }
    if ((device.GetSubgroupSupportedStages() & VK_SHADER_STAGE_COMPUTE_BIT) == 0) {
        return false;
    }
    constexpr VkFormatFeatureFlags storage =
        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    for (const VkFormat format :
         {VK_FORMAT_R8_UINT, VK_FORMAT_R16G16_SINT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R32_SFLOAT,
          VK_FORMAT_R16G16B16A16_SFLOAT}) {
        if (!device.IsFormatSupported(format, storage, FormatType::Optimal)) {
            return false;
        }
    }
    return device.IsFormatSupported(VK_FORMAT_R8G8_UNORM,
                                    storage | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT,
                                    FormatType::Optimal) &&
           device.IsFormatSupported(VK_FORMAT_R32_UINT,
                                    storage | VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT,
                                    FormatType::Optimal);
}

[[nodiscard]] bool IsSrgb(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_R8G8B8_SRGB:
    case VK_FORMAT_B8G8R8_SRGB:
        return true;
    default:
        return false;
    }
}

/// The scene state the log lines show, as a value to compare (bit 3: there is one).
[[nodiscard]] u32 SceneState(bool depth_inverted, bool camera_valid, bool has_motion) {
    return (depth_inverted ? 1u : 0u) | (camera_valid ? 2u : 0u) | (has_motion ? 4u : 0u) | 8u;
}

[[nodiscard]] u32 Groups(u32 size, u32 tile) {
    return ((std::max)(size, 1u) + tile - 1) / tile;
}

/// ffxSpdSetup over a whole rectangle: 64x64 tiles and the mips its size implies.
struct SpdSetup {
    u32 groups_x;
    u32 groups_y;
    u32 mips;
};

[[nodiscard]] SpdSetup SpdFor(u32 width, u32 height) {
    width = (std::max)(width, 1u);
    height = (std::max)(height, 1u);
    return SpdSetup{
        .groups_x = (width - 1) / 64 + 1,
        .groups_y = (height - 1) / 64 + 1,
        .mips = static_cast<u32>((std::min)(
            std::floor(std::log2(static_cast<f32>((std::max)(width, height)))), 12.0f)),
    };
}

} // Anonymous namespace

struct SinkFsr3Fi::Impl {
    struct Texture {
        vk::Image image;
        vk::ImageView view;                ///< every level
        std::vector<vk::ImageView> levels; ///< one view per level, for images with mips
    };

    /// The render-size images Prepare writes and Generate reads (made for the largest render size
    /// seen: a game's dynamic resolution keeps them; nothing in them outlives a game frame).
    struct Scene {
        Texture dilated_depth;
        Texture dilated_motion;
        Texture reconstructed_previous_depth;
        Texture reconstructed_interpolated_depth;
        Texture game_mv_x;
        Texture game_mv_y;
        Texture of_mv_x; ///< at least the flow grid's size
        Texture of_mv_y;
        Texture disocclusion_mask;
        Texture zero_motion; ///< for scenes without motion vectors
        Texture depth_copy;  ///< the depth's rectangle moved to the corner
        Texture motion_copy; ///< the motion's rectangle moved to the corner
        VkExtent2D size{};
    };

    /// The display-size images: the optical flow's, the previous colour, the inpainting pyramid,
    /// the output and the counters.
    struct Picture {
        std::array<Texture, 2> luma; ///< R8_UINT pyramids, ping-pong on parity
        std::array<std::array<Texture, OF_LEVELS>, 2> flow; ///< one image a level (rounded up)
        Texture flow_vector;     ///< the flow the interpolation reads
        Texture flow_confidence; ///< zero: the SDK binds none
        Texture scd_histogram;
        Texture scd_previous_histogram;
        Texture scd_temp;
        Texture scd_output;
        Texture inpainting_pyramid;
        Texture distortion_field; ///< 1x1, zero: no lens distortion
        Texture previous_color;   ///< the last interval's end, in the colour's format
        Texture work;   ///< WORK_FORMAT: what the interpolation and inpainting passes write
        Texture output; ///< the presented format (OutputFormat()), blitted from `work`
        /// EDEN_NVN_FG_DEBUG=mosaic / mosaic2 only, WORK_FORMAT: the interpolation pass's output
        /// before the inpainting, the final frame before the mosaic overwrites it, and the
        /// mosaic2 drawing.
        Texture debug_interpolated;
        Texture debug_final;
        Texture debug_mosaic;
        vk::Buffer counters;
        VkExtent2D size{};
        VkFormat color_format{VK_FORMAT_UNDEFINED};
        VkFormat output_format{VK_FORMAT_UNDEFINED};
        std::array<u32, OF_LEVELS> flow_width{};
        std::array<u32, OF_LEVELS> flow_height{};
        u32 pyramid_levels{};
    };

    struct Pass {
        vk::DescriptorSetLayout set_layout;
        vk::PipelineLayout layout;
        vk::ShaderModule module;
        vk::Pipeline pipeline;
        std::span<const Bind> binds;
        /// The pass declares s_LinearClamp at binding 1000: Dispatch pushes the sampler.
        bool sampler{};
    };

    /// A descriptor of a dispatch: an image view, or a range of a buffer.
    struct Bound {
        VkImageView view{};
        VkBuffer buffer{};
        VkDeviceSize offset{};
        VkDeviceSize size{};
    };

    /// What Prepare kept for this present's Generate.
    struct Prepared {
        std::shared_ptr<Scene> scene;
        u64 present{};
        bool valid{};
        bool reset{};
        bool depth_inverted{};
        bool camera_valid{};
        bool has_motion{};
        VkExtent2D render{};
        std::array<f32, 4> device_to_view_depth{};
        f32 tan_half_fov{};
        f32 camera_near{};
        f32 camera_far{};
        std::array<f32, 2> jitter{};
        std::array<f32, 2> motion_scale{};
    };

    Impl(const Device& device_, MemoryAllocator& allocator_)
        : device{device_}, allocator{allocator_} {}

    Texture MakeTexture(VkFormat format, u32 width, u32 height, u32 levels = 1,
                        VkImageUsageFlags usage = INTERNAL_USAGE);
    std::shared_ptr<Scene> MakeScene(VkExtent2D size);
    std::shared_ptr<Picture> MakePicture(VkExtent2D size, VkFormat color_format,
                                         VkFormat output_format);
    bool EnsurePasses();
    void Dispatch(vk::CommandBuffer cmd, PassId id, std::span<const Bound> bound, u32 groups_x,
                  u32 groups_y, u32 groups_z = 1) const;
    std::shared_ptr<vk::Buffer> MakeUniforms(VkDeviceSize size);
    VkFormat PickOutputFormat(VkFormat color_format, bool pq) const;
    void InitializeImages(vk::CommandBuffer cmd, std::span<const VkImage> images) const;
    void Fail(const char* what, const char* detail);
    void Count(Reason reason);

    bool Prepare(vk::CommandBuffer cmd, const SceneInputs& in,
                 std::vector<std::shared_ptr<void>>& keepalive);
    bool Generate(vk::CommandBuffer cmd, const PresentInputs& in,
                  std::vector<std::shared_ptr<void>>& keepalive);

    const Device& device;
    MemoryAllocator& allocator;
    mutable std::mutex mutex;
    std::atomic<bool> failed{};
    vk::Sampler linear_sampler;
    std::vector<Pass> passes;

    std::shared_ptr<Scene> scene;
    std::shared_ptr<Picture> picture;
    Prepared prepared;

    // The history of the picture.
    bool has_previous{};     ///< picture->previous_color holds the last present's colour
    u64 last_present{};      ///< the present that colour belongs to
    u32 parity{};            ///< picture->luma[parity] is written next
    u32 of_frame_index{};    ///< cbOF's frame index: 0 at a reset
    std::array<u32, 4> last_rect{};
    bool last_pq{};
    f32 last_max_luminance{};
    bool last_hudless{};
    VkExtent2D last_display{}; ///< for Prepare's constants (the display size is Generate's)

    /// The scene state (depth inverted, camera valid, motion given; bit 3: logged at all) the
    /// "scene images" and "context" lines last showed: they are logged again when it changes.
    u32 logged_scene_state{};
    u32 logged_context_state{};
    /// Prepare calls for prepared.present (more than one: the last one's scene is used).
    u32 prepares_this_present{};

    u64 frame_counter{}; ///< one a Generate call
    std::array<u64, ReasonCount> reasons{};
};

void SinkFsr3Fi::Impl::Fail(const char* what, const char* detail) {
    if (!failed) {
        LOG_ERROR(Render_Vulkan,
                  "[nvn] fsr3 fg: {} failed ({}); AMD FSR 3.1 frame generation stays off for the "
                  "session",
                  what, detail);
    }
    failed = true;
}

void SinkFsr3Fi::Impl::Count(Reason reason) {
    ++reasons[reason];
    ++frame_counter;
    if (frame_counter % STATISTICS_PERIOD != 0) {
        return;
    }
    LOG_INFO(Render_Vulkan,
             "[nvn] fsr3 fg: last {} presents: {} frames made; none at {} (not prepared), {} "
             "(reset), {} (first frame), {} (size change), {} (present gap), {} (colour unusable)",
             STATISTICS_PERIOD, reasons[ReasonMade], reasons[ReasonNotPrepared],
             reasons[ReasonReset], reasons[ReasonFirstFrame], reasons[ReasonSizeChange],
             reasons[ReasonPresentGap], reasons[ReasonUnusable]);
    reasons = {};
}

bool SinkFsr3Fi::Impl::EnsurePasses() {
    if (!passes.empty()) {
        return true;
    }
    if (failed) {
        return false;
    }
    struct Source {
        std::span<const Bind> binds;
        std::span<const u32> code;
        bool sampler;
        bool push_constants;
    };
    std::array<Source, PassCount> sources;
    sources[PassOfPrepareLuma] = {OF_PREPARE_LUMA, FSR3_OF_PREPARE_LUMA_COMP_SPV, false, false};
    sources[PassOfLuminancePyramid] = {OF_LUMINANCE_PYRAMID, FSR3_OF_LUMINANCE_PYRAMID_COMP_SPV,
                                       false, false};
    sources[PassOfScdHistogram] = {OF_SCD_HISTOGRAM, FSR3_OF_GENERATE_SCD_HISTOGRAM_COMP_SPV,
                                   false, false};
    sources[PassOfScdDivergence] = {OF_SCD_DIVERGENCE, FSR3_OF_COMPUTE_SCD_DIVERGENCE_COMP_SPV,
                                    false, false};
    sources[PassOfSearch] = {OF_SEARCH, FSR3_OF_COMPUTE_OPTICAL_FLOW_V5_COMP_SPV, false, false};
    sources[PassOfFilter] = {OF_FILTER, FSR3_OF_FILTER_OPTICAL_FLOW_V5_COMP_SPV, false, false};
    sources[PassOfScale] = {OF_SCALE, FSR3_OF_SCALE_OPTICAL_FLOW_V5_COMP_SPV, false, false};
    sources[PassFiReconstructAndDilate] = {FI_RECONSTRUCT_AND_DILATE,
                                           FSR3_FI_RECONSTRUCT_AND_DILATE_COMP_SPV, true, false};
    sources[PassFiReconstructAndDilateZfwd] = {
        FI_RECONSTRUCT_AND_DILATE, FSR3_FI_RECONSTRUCT_AND_DILATE_ZFWD_COMP_SPV, true, false};
    sources[PassFiSetup] = {FI_SETUP, FSR3_FI_SETUP_COMP_SPV, true, false};
    sources[PassFiReconstructPreviousDepth] = {
        FI_RECONSTRUCT_PREVIOUS_DEPTH, FSR3_FI_RECONSTRUCT_PREVIOUS_DEPTH_COMP_SPV, true, false};
    sources[PassFiReconstructPreviousDepthZfwd] = {
        FI_RECONSTRUCT_PREVIOUS_DEPTH, FSR3_FI_RECONSTRUCT_PREVIOUS_DEPTH_ZFWD_COMP_SPV, true,
        false};
    sources[PassFiGameMotionVectorField] = {
        FI_GAME_MOTION_VECTOR_FIELD, FSR3_FI_GAME_MOTION_VECTOR_FIELD_COMP_SPV, true, false};
    sources[PassFiGameVectorFieldPyramid] = {
        FI_GAME_VECTOR_FIELD_PYRAMID, FSR3_FI_GAME_VECTOR_FIELD_INPAINTING_PYRAMID_COMP_SPV, true,
        false};
    sources[PassFiOpticalFlowVectorField] = {
        FI_OPTICAL_FLOW_VECTOR_FIELD, FSR3_FI_OPTICAL_FLOW_VECTOR_FIELD_COMP_SPV, true, false};
    sources[PassFiDisocclusionMask] = {FI_DISOCCLUSION_MASK, FSR3_FI_DISOCCLUSION_MASK_COMP_SPV,
                                       true, false};
    sources[PassFiDisocclusionMaskZfwd] = {FI_DISOCCLUSION_MASK,
                                           FSR3_FI_DISOCCLUSION_MASK_ZFWD_COMP_SPV, true, false};
    sources[PassFiInterpolate] = {FI_INTERPOLATE, FSR3_FI_INTERPOLATE_COMP_SPV, true, false};
    sources[PassFiInpaintingPyramid] = {FI_INPAINTING_PYRAMID,
                                        FSR3_FI_INPAINTING_PYRAMID_COMP_SPV, true, false};
    sources[PassFiInpainting] = {FI_INPAINTING, FSR3_FI_INPAINTING_COMP_SPV, true, false};
    sources[PassCopy] = {COPY, NVN_FSR3_FI_COPY_COMP_SPV, false, true};
    sources[PassFinish] = {FINISH, NVN_FSR3_FI_FINISH_COMP_SPV, false, true};
    sources[PassDebugDraw] = {DEBUG_DRAW, NVN_FSR3_FI_DEBUG_COMP_SPV, false, true};
    sources[PassProbe] = {FI_INTERPOLATE, NVN_FSR3_FI_PROBE_COMP_SPV, true, false};

    std::vector<Pass> made(PassCount);
    try {
        const vk::Device& logical = device.GetLogical();
        if (!linear_sampler) {
            // The one sampler the interpolation passes declare (s_LinearClamp).
            linear_sampler = logical.CreateSampler(VkSamplerCreateInfo{
                .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .magFilter = VK_FILTER_LINEAR,
                .minFilter = VK_FILTER_LINEAR,
                .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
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
        }
        for (size_t id = 0; id < PassCount; ++id) {
            const Source& source = sources[id];
            Pass& pass = made[id];
            pass.binds = source.binds;
            pass.sampler = source.sampler;
            std::vector<VkDescriptorSetLayoutBinding> bindings;
            for (const Bind& bind : source.binds) {
                const VkDescriptorType type =
                    bind.kind == Kind::Texture   ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                    : bind.kind == Kind::Image   ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                    : bind.kind == Kind::Uniform ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                                 : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                bindings.push_back({
                    .binding = bind.binding,
                    .descriptorType = type,
                    .descriptorCount = 1,
                    .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                    .pImmutableSamplers = nullptr,
                });
            }
            if (source.sampler) {
                // Not an immutable sampler: in a push descriptor set an immutable sampler that
                // is never written read as 0 here (the disocclusion mask came back empty through
                // textureLod while texelFetch saw it, one NVIDIA driver, 2026-11-28). Dispatch pushes
                // the sampler like every other descriptor.
                bindings.push_back({
                    .binding = 1000,
                    .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
                    .descriptorCount = 1,
                    .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                    .pImmutableSamplers = nullptr,
                });
            }
            pass.set_layout = logical.CreateDescriptorSetLayout({
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                .pNext = nullptr,
                .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                .bindingCount = static_cast<u32>(bindings.size()),
                .pBindings = bindings.data(),
            });
            const VkPushConstantRange push_range{
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                .offset = 0,
                .size = PUSH_CONSTANTS_SIZE,
            };
            pass.layout = logical.CreatePipelineLayout({
                .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .setLayoutCount = 1,
                .pSetLayouts = pass.set_layout.address(),
                .pushConstantRangeCount = source.push_constants ? 1u : 0u,
                .pPushConstantRanges = source.push_constants ? &push_range : nullptr,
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
    passes = std::move(made);
    LOG_INFO(Render_Vulkan,
             "[nvn] fsr3 fg: AMD FSR 3.1 frame generation passes made (7 optical flow, 10 frame "
             "interpolation, 3 of them for both depth directions, {} pipelines)",
             static_cast<u32>(PassCount));
    return true;
}

SinkFsr3Fi::Impl::Texture SinkFsr3Fi::Impl::MakeTexture(VkFormat format, u32 width, u32 height,
                                                        u32 levels, VkImageUsageFlags usage) {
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
        .usage = usage,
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

std::shared_ptr<SinkFsr3Fi::Impl::Scene> SinkFsr3Fi::Impl::MakeScene(VkExtent2D size) {
    const u32 w = size.width;
    const u32 h = size.height;
    auto s = std::make_shared<Scene>();
    s->size = size;
    s->dilated_depth = MakeTexture(VK_FORMAT_R32_SFLOAT, w, h);
    s->dilated_motion = MakeTexture(VK_FORMAT_R16G16_SFLOAT, w, h);
    s->reconstructed_previous_depth = MakeTexture(VK_FORMAT_R32_UINT, w, h);
    s->reconstructed_interpolated_depth = MakeTexture(VK_FORMAT_R32_UINT, w, h);
    s->game_mv_x = MakeTexture(VK_FORMAT_R32_UINT, w, h);
    s->game_mv_y = MakeTexture(VK_FORMAT_R32_UINT, w, h);
    s->of_mv_x = MakeTexture(VK_FORMAT_R32_UINT, w, h);
    s->of_mv_y = MakeTexture(VK_FORMAT_R32_UINT, w, h);
    s->disocclusion_mask = MakeTexture(VK_FORMAT_R8G8_UNORM, w, h);
    s->zero_motion = MakeTexture(VK_FORMAT_R16G16_SFLOAT, w, h);
    s->depth_copy = MakeTexture(VK_FORMAT_R32_SFLOAT, w, h);
    s->motion_copy = MakeTexture(VK_FORMAT_R16G16_SFLOAT, w, h);
    return s;
}

std::shared_ptr<SinkFsr3Fi::Impl::Picture> SinkFsr3Fi::Impl::MakePicture(VkExtent2D size,
                                                                         VkFormat color_format,
                                                                         VkFormat output_format) {
    const u32 w = size.width;
    const u32 h = size.height;
    auto p = std::make_shared<Picture>();
    p->size = size;
    p->color_format = color_format;
    p->output_format = output_format;
    // The flow pyramid's levels halve rounding up, which a mip chain does not: one image a level,
    // as the SDK allocates them. The luma pyramid halves rounding down: one mipped image.
    p->flow_width[0] = Groups(w, OF_BLOCK_SIZE);
    p->flow_height[0] = Groups(h, OF_BLOCK_SIZE);
    for (u32 level = 1; level < OF_LEVELS; ++level) {
        p->flow_width[level] = (p->flow_width[level - 1] + 1) / 2;
        p->flow_height[level] = (p->flow_height[level - 1] + 1) / 2;
    }
    const u32 luma_levels = (std::min)(
        OF_LEVELS,
        static_cast<u32>(std::floor(std::log2(static_cast<f32>((std::max)(w, h))))) + 1);
    for (size_t i = 0; i < 2; ++i) {
        p->luma[i] = MakeTexture(VK_FORMAT_R8_UINT, w, h, luma_levels);
        for (u32 level = 0; level < OF_LEVELS; ++level) {
            p->flow[i][level] = MakeTexture(VK_FORMAT_R16G16_SINT, p->flow_width[level],
                                            p->flow_height[level]);
        }
    }
    p->flow_vector = MakeTexture(VK_FORMAT_R16G16_SINT, p->flow_width[0], p->flow_height[0]);
    p->flow_confidence = MakeTexture(VK_FORMAT_R32_UINT, p->flow_width[0], p->flow_height[0]);
    p->scd_histogram = MakeTexture(VK_FORMAT_R32_UINT, SCD_HISTOGRAM_WIDTH, 1);
    p->scd_previous_histogram = MakeTexture(VK_FORMAT_R32_SFLOAT, SCD_HISTOGRAM_WIDTH, 1);
    p->scd_temp = MakeTexture(VK_FORMAT_R32_UINT, 3, 1);
    p->scd_output = MakeTexture(VK_FORMAT_R32_UINT, 3, 1);
    const u32 pyramid_w = (std::max)(w / 2, 1u);
    const u32 pyramid_h = (std::max)(h / 2, 1u);
    const f32 pyramid_largest = static_cast<f32>((std::max)(pyramid_w, pyramid_h));
    p->pyramid_levels =
        (std::min)(PYRAMID_MIPS, static_cast<u32>(std::floor(std::log2(pyramid_largest))) + 1);
    p->inpainting_pyramid =
        MakeTexture(VK_FORMAT_R16G16B16A16_SFLOAT, pyramid_w, pyramid_h, p->pyramid_levels);
    p->distortion_field = MakeTexture(VK_FORMAT_R8G8_UNORM, 1, 1);
    p->previous_color =
        MakeTexture(color_format, w, h, 1,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    p->work = MakeTexture(WORK_FORMAT, w, h);
    // The output is only blitted into and copied from (no storage access).
    p->output = MakeTexture(output_format, w, h, 1,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    if (Debug() == DebugView::Mosaic || Debug() == DebugView::Mosaic2 ||
        Debug() == DebugView::Mosaic3 || Debug() == DebugView::Probe) {
        p->debug_interpolated = MakeTexture(WORK_FORMAT, w, h);
        p->debug_final = MakeTexture(WORK_FORMAT, w, h);
        p->debug_mosaic = MakeTexture(WORK_FORMAT, w, h);
    }
    p->counters = allocator.CreateBuffer(
        VkBufferCreateInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = COUNTERS_BYTES,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        },
        MemoryUsage::DeviceLocal);
    return p;
}

std::shared_ptr<vk::Buffer> SinkFsr3Fi::Impl::MakeUniforms(VkDeviceSize size) {
    auto buffer = std::make_shared<vk::Buffer>(allocator.CreateBuffer(
        VkBufferCreateInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = size,
            .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        },
        MemoryUsage::Upload));
    if (buffer->Mapped().size() < size) {
        return nullptr;
    }
    return buffer;
}

VkFormat SinkFsr3Fi::Impl::PickOutputFormat(VkFormat color_format, bool pq) const {
    // The passes write WORK_FORMAT; the output is a blit target in the presented format.
    {
        // (For the log: whether the presented format could have been read and written without
        // a format qualifier, as the first version of this backend did with it.)
        const VkFormatProperties3 properties =
            device.GetPhysical().GetFormatProperties3(color_format);
        LogOnce(fmt::format(
            "colour format {}: storage read without format {}, write without format {} "
            "(format features 2 {:#x}); the passes write RGBA16F and the output is blitted",
            static_cast<u32>(color_format),
            (properties.optimalTilingFeatures &
             VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT) != 0,
            (properties.optimalTilingFeatures &
             VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT) != 0,
            static_cast<u64>(properties.optimalTilingFeatures)));
    }
    constexpr VkFormatFeatureFlags blit_target =
        VK_FORMAT_FEATURE_BLIT_DST_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
        VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
    for (const VkFormat format :
         {color_format, pq ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM}) {
        if (device.IsFormatSupported(format, blit_target, FormatType::Optimal)) {
            if (format != color_format) {
                LogOnce(fmt::format("the colour's format {} cannot be a blit target here: the "
                                    "made frames are in format {} (OutputFormat(); copy them "
                                    "with a blit)",
                                    static_cast<u32>(color_format), static_cast<u32>(format)));
            }
            return format;
        }
    }
    return VK_FORMAT_R16G16B16A16_SFLOAT;
}

void SinkFsr3Fi::Impl::InitializeImages(vk::CommandBuffer cmd,
                                        std::span<const VkImage> images) const {
    std::vector<VkImageMemoryBarrier> barriers;
    for (const VkImage image : images) {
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
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, {},
                        {}, barriers);
    for (const VkImage image : images) {
        cmd.ClearColorImage(image, VK_IMAGE_LAYOUT_GENERAL, VkClearColorValue{}, ALL_LEVELS);
    }
}

void SinkFsr3Fi::Impl::Dispatch(vk::CommandBuffer cmd, PassId id, std::span<const Bound> bound,
                                u32 groups_x, u32 groups_y, u32 groups_z) const {
    const Pass& pass = passes[id];
    std::array<VkDescriptorImageInfo, 21> images;
    std::array<VkDescriptorBufferInfo, 21> buffers;
    std::array<VkWriteDescriptorSet, 21> writes;
    u32 count = static_cast<u32>((std::min)(bound.size(), pass.binds.size()));
    for (u32 index = 0; index < count; ++index) {
        const Bind& bind = pass.binds[index];
        VkWriteDescriptorSet& write = writes[index];
        write = VkWriteDescriptorSet{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = nullptr,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = bind.binding,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .pImageInfo = nullptr,
            .pBufferInfo = nullptr,
            .pTexelBufferView = nullptr,
        };
        if (bind.kind == Kind::Uniform || bind.kind == Kind::Storage) {
            buffers[index] = VkDescriptorBufferInfo{
                .buffer = bound[index].buffer,
                .offset = bound[index].offset,
                .range = bound[index].size,
            };
            write.descriptorType = bind.kind == Kind::Uniform ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                                              : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &buffers[index];
        } else {
            images[index] = VkDescriptorImageInfo{
                .sampler = VK_NULL_HANDLE,
                .imageView = bound[index].view,
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            };
            write.descriptorType = bind.kind == Kind::Image ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                            : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            write.pImageInfo = &images[index];
        }
    }
    if (pass.sampler) {
        // s_LinearClamp (binding 1000), pushed with the rest.
        images[count] = VkDescriptorImageInfo{
            .sampler = *linear_sampler,
            .imageView = VK_NULL_HANDLE,
            .imageLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        writes[count] = VkWriteDescriptorSet{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = nullptr,
            .dstSet = VK_NULL_HANDLE,
            .dstBinding = 1000,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
            .pImageInfo = &images[count],
            .pBufferInfo = nullptr,
            .pTexelBufferView = nullptr,
        };
        ++count;
    }
    cmd.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *pass.pipeline);
    cmd.PushDescriptorSetKHR(VK_PIPELINE_BIND_POINT_COMPUTE, *pass.layout, 0,
                             std::span<const VkWriteDescriptorSet>{writes.data(), count});
    cmd.Dispatch((std::max)(groups_x, 1u), (std::max)(groups_y, 1u), (std::max)(groups_z, 1u));
    // The next pass reads what this one wrote (everything stays in GENERAL; the pyramids read
    // their own levels back across work groups).
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        MemoryBarrier(VK_ACCESS_SHADER_WRITE_BIT,
                                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT));
}

bool SinkFsr3Fi::Impl::Prepare(vk::CommandBuffer cmd, const SceneInputs& in,
                               std::vector<std::shared_ptr<void>>& keepalive) {
    if (failed) {
        return false;
    }
    if (!in.depth.Valid() || in.depth.width == 0 || in.depth.height == 0) {
        LogOnce("a scene without a depth image: no frames are made for it");
        return false;
    }
    const VkExtent2D render{in.depth.width, in.depth.height};
    bool has_motion = in.motion.Valid();
    if (has_motion && (in.motion.width != render.width || in.motion.height != render.height)) {
        LogOnce(fmt::format("the motion vectors ({}x{}) are not the depth's {}x{}: frames are "
                            "made with zero motion",
                            in.motion.width, in.motion.height, render.width, render.height));
        has_motion = false;
    }

    const std::scoped_lock lock{mutex};
    if (!EnsurePasses()) {
        return false;
    }
    // The optical flow's vector field is written over the flow grid of the last display size seen
    // (Generate checks it against these images).
    const VkExtent2D flow{Groups(last_display.width, OF_BLOCK_SIZE),
                          Groups(last_display.height, OF_BLOCK_SIZE)};
    const VkExtent2D wanted{(std::max)(render.width, flow.width),
                            (std::max)(render.height, flow.height)};
    bool fresh = false;
    if (!scene || wanted.width > scene->size.width || wanted.height > scene->size.height) {
        const VkExtent2D size{(std::max)(wanted.width, scene ? scene->size.width : 0u),
                              (std::max)(wanted.height, scene ? scene->size.height : 0u)};
        try {
            scene = MakeScene(size);
        } catch (const vk::Exception& exception) {
            scene.reset();
            prepared = {};
            Fail("image creation", exception.what());
            return false;
        }
        fresh = true;
    }
    const std::shared_ptr<Scene> scene_images = scene;
    Scene& s = *scene_images;
    keepalive.push_back(scene_images);

    // The camera: the depth-to-view-space factors (view = [1] / (depth - [0])) and the tangents of
    // half the field of view, from the scene's projection or typical values (nvn_fsr3.cpp).
    std::array<f32, 4> device_to_view_depth{};
    f32 tan_half_fov = 0.0f;
    f32 camera_near = CAMERA_NEAR;
    f32 camera_far = CAMERA_FAR;
    const bool camera = in.camera_valid && std::isfinite(in.depth_a) && std::isfinite(in.depth_b) &&
                        in.depth_b != 0.0f && in.tan_half_fov_x > 0.0f &&
                        in.tan_half_fov_y > 0.0f;
    if (camera) {
        device_to_view_depth = {in.depth_a, in.depth_b, in.tan_half_fov_x, in.tan_half_fov_y};
        tan_half_fov = in.tan_half_fov_x;
        // The planes for the SDK's cameraNear / cameraFar (no pass reads them): the distances at
        // stored depths 1 and 0.
        const auto distance = [&](f32 stored) {
            const f32 denominator = stored - in.depth_a;
            const f32 v = std::abs(denominator) > FLT_EPSILON ? in.depth_b / denominator : FLT_MAX;
            return v > 0.0f ? v : FLT_MAX;
        };
        camera_near = distance(in.depth_inverted ? 1.0f : 0.0f);
        camera_far = distance(in.depth_inverted ? 0.0f : 1.0f);
    } else {
        const f32 aspect = static_cast<f32>(render.width) / static_cast<f32>(render.height);
        const f32 cot_half_fov = std::cos(0.5f * CAMERA_FOV) / std::sin(0.5f * CAMERA_FOV);
        if (in.depth_inverted) {
            device_to_view_depth[0] = -1.0f * (0.0f + FLT_EPSILON);
            device_to_view_depth[1] = CAMERA_NEAR;
            camera_far = FLT_MAX;
        } else {
            const f32 q = CAMERA_FAR / (CAMERA_NEAR - CAMERA_FAR);
            device_to_view_depth[0] = -1.0f * q;
            device_to_view_depth[1] = q * CAMERA_NEAR;
        }
        device_to_view_depth[2] = 1.0f / (cot_half_fov / aspect);
        device_to_view_depth[3] = 1.0f / cot_half_fov;
        tan_half_fov = std::tan(CAMERA_FOV * 0.5f) * aspect;
    }
    const u32 state = SceneState(in.depth_inverted, camera, has_motion);
    if (fresh || state != logged_scene_state) {
        logged_scene_state = state;
        LOG_INFO(Render_Vulkan,
                 "[nvn] fsr3 fg: scene images for up to {}x{} (render {}x{} at {},{}, {} depth, "
                 "camera {}, motion {}; depth format {}, motion scale {}x{})",
                 s.size.width, s.size.height, render.width, render.height, in.depth.x,
                 in.depth.y, in.depth_inverted ? "reversed" : "forward",
                 camera ? fmt::format("from the scene (a {} b {} tan {} {})", in.depth_a,
                                      in.depth_b, in.tan_half_fov_x, in.tan_half_fov_y)
                        : std::string{"typical"},
                 has_motion ? "given" : "zero", static_cast<u32>(in.depth.format),
                 in.motion_scale[0], in.motion_scale[1]);
    }

    // The reconstruct-and-dilate pass's cbFI. The display size is Generate's; the pass only takes
    // it for a 0.1-pixel cut-off on tiny motion, so the last one seen (or the render size) serves.
    const VkExtent2D display = last_display.width != 0 ? last_display : render;
    FiConstants k{};
    k.render_size = {static_cast<s32>(render.width), static_cast<s32>(render.height)};
    k.display_size = {static_cast<s32>(display.width), static_cast<s32>(display.height)};
    k.display_size_rcp = {1.0f / static_cast<f32>(display.width),
                          1.0f / static_cast<f32>(display.height)};
    k.camera_near = camera_near;
    k.camera_far = camera_far;
    k.upscaler_target_size = k.display_size;
    k.device_to_view_depth = device_to_view_depth;
    k.distortion_field_size = {1, 1};
    k.optical_flow_scale = {1.0f / static_cast<f32>(display.width),
                            1.0f / static_cast<f32>(display.height)};
    k.optical_flow_block_size = static_cast<s32>(OF_BLOCK_SIZE);
    k.max_render_size = {static_cast<s32>(s.size.width), static_cast<s32>(s.size.height)};
    k.num_instances = 1;
    k.interpolation_rect_size = k.display_size;
    k.min_max_luminance = {0.0f, 1.0f};
    k.tan_half_fov = tan_half_fov;
    k.jitter = in.jitter;
    // Streamline's mvecScale makes the vectors normalized, which is what the LOW_RES_MOTION_VECTORS
    // permutation's scale has to make of them (LoadInputMotionVector: vector * scale = UV motion).
    k.motion_vector_scale = has_motion ? in.motion_scale : std::array<f32, 2>{1.0f, 1.0f};

    std::shared_ptr<vk::Buffer> uniform_buffer;
    try {
        uniform_buffer = MakeUniforms(sizeof(FiConstants));
    } catch (const vk::Exception& exception) {
        Fail("buffer creation", exception.what());
        return false;
    }
    if (!uniform_buffer) {
        Fail("buffer creation", "the constants' buffer is not mapped");
        return false;
    }
    std::memcpy(uniform_buffer->Mapped().data(), &k, sizeof(k));
    uniform_buffer->Flush();
    keepalive.push_back(uniform_buffer);
    const Bound cb_fi{.buffer = **uniform_buffer, .offset = 0, .size = sizeof(FiConstants)};

    // The inputs come from the game's draws (the caller ordered them after their writers); our
    // images from the last frame's passes.
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                        MemoryBarrier(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                          VK_ACCESS_TRANSFER_READ_BIT |
                                          VK_ACCESS_TRANSFER_WRITE_BIT));
    if (fresh) {
        const std::array<VkImage, 12> images{
            *s.dilated_depth.image,
            *s.dilated_motion.image,
            *s.reconstructed_previous_depth.image,
            *s.reconstructed_interpolated_depth.image,
            *s.game_mv_x.image,
            *s.game_mv_y.image,
            *s.of_mv_x.image,
            *s.of_mv_y.image,
            *s.disocclusion_mask.image,
            *s.zero_motion.image,
            *s.depth_copy.image,
            *s.motion_copy.image,
        };
        InitializeImages(cmd, images);
    }
    {
        // The reconstructed previous depth collects the nearest depth with an atomic max
        // (reversed) or min (forward): it starts at the far plane's bits.
        VkClearColorValue value{};
        value.uint32[0] = in.depth_inverted ? 0u : 0x3f800000u; // 0.0f : 1.0f
        cmd.ClearColorImage(*s.reconstructed_previous_depth.image, VK_IMAGE_LAYOUT_GENERAL, value,
                            ALL_LEVELS);
    }
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                        MemoryBarrier(VK_ACCESS_TRANSFER_WRITE_BIT,
                                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT));

    const auto tex = [](const Texture& texture) { return Bound{.view = *texture.view}; };
    // The passes read their inputs from texel (0, 0): a rectangle elsewhere is copied there first
    // (nvn_fsr3_fi_copy.comp; a depth image cannot be the source of a transfer into a colour one).
    const auto copy_to_corner = [&](const SinkDlss::Image& image, const Texture& target) {
        const std::array<Bound, 2> bound{Bound{.view = image.view}, tex(target)};
        const CopyConstants constants{
            .offset = {static_cast<s32>(image.x), static_cast<s32>(image.y)},
            .size = {render.width, render.height},
        };
        cmd.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *passes[PassCopy].pipeline);
        cmd.PushConstants(*passes[PassCopy].layout, VK_SHADER_STAGE_COMPUTE_BIT, constants);
        Dispatch(cmd, PassCopy, bound, Groups(render.width, 8), Groups(render.height, 8));
    };
    Bound depth{.view = in.depth.view};
    if (in.depth.x != 0 || in.depth.y != 0) {
        copy_to_corner(in.depth, s.depth_copy);
        depth = tex(s.depth_copy);
    }
    Bound motion = tex(s.zero_motion);
    if (has_motion) {
        motion = Bound{.view = in.motion.view};
        if (in.motion.x != 0 || in.motion.y != 0) {
            copy_to_corner(in.motion, s.motion_copy);
            motion = tex(s.motion_copy);
        }
    }
    {
        const std::array bound{motion,
                               depth,
                               tex(s.reconstructed_previous_depth),
                               tex(s.dilated_motion),
                               tex(s.dilated_depth),
                               cb_fi};
        Dispatch(cmd,
                 in.depth_inverted ? PassFiReconstructAndDilate : PassFiReconstructAndDilateZfwd,
                 bound, Groups(render.width, 8), Groups(render.height, 8));
    }

    prepares_this_present =
        prepared.valid && prepared.present == in.present ? prepares_this_present + 1 : 1;
    if (prepares_this_present > 1) {
        LogOnce(fmt::format("{} scene passes for one present (render {}x{}): frames are made "
                            "from the last one",
                            prepares_this_present, render.width, render.height));
    }
    prepared = Prepared{
        .scene = scene_images,
        .present = in.present,
        .valid = true,
        .reset = in.reset,
        .depth_inverted = in.depth_inverted,
        .camera_valid = camera,
        .has_motion = has_motion,
        .render = render,
        .device_to_view_depth = device_to_view_depth,
        .tan_half_fov = tan_half_fov,
        .camera_near = camera_near,
        .camera_far = camera_far,
        .jitter = in.jitter,
        .motion_scale = k.motion_vector_scale,
    };
    return true;
}

bool SinkFsr3Fi::Impl::Generate(vk::CommandBuffer cmd, const PresentInputs& in,
                                std::vector<std::shared_ptr<void>>& keepalive) {
    const std::scoped_lock lock{mutex};
    if (failed) {
        Count(ReasonUnusable);
        return false;
    }
    const SinkDlss::Image& color = in.color;
    const VkExtent2D display = color.size;
    const auto unusable = [&](std::string why) {
        LogOnce(std::move(why));
        // Whatever comes next starts a new history.
        has_previous = false;
        Count(ReasonUnusable);
        return false;
    };
    if (!color.Valid() || color.format == VK_FORMAT_UNDEFINED || display.width == 0 ||
        display.height == 0 || color.width == 0 ||
        color.height == 0 || color.x + color.width > display.width ||
        color.y + color.height > display.height) {
        return unusable(fmt::format("the presented colour ({}x{}, picture {}x{} at {},{}) cannot "
                                    "be interpolated",
                                    display.width, display.height, color.width, color.height,
                                    color.x, color.y));
    }
    if (IsSrgb(color.format)) {
        return unusable(fmt::format("the presented colour's format {} is sRGB (sampling decodes "
                                    "it, the passes want display-encoded values): no frames",
                                    static_cast<u32>(color.format)));
    }
    // (A usage of 0 is a caller that does not say: trusted.)
    const auto usable_usage = [](VkImageUsageFlags usage) {
        constexpr VkImageUsageFlags needed =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        return usage == 0 || (usage & needed) == needed;
    };
    if (!usable_usage(color.usage)) {
        return unusable("the presented colour cannot be sampled or copied: no frames");
    }
    bool hudless = in.hudless.Valid();
    if (hudless && (in.hudless.format != color.format || in.hudless.size.width != display.width ||
                    in.hudless.size.height != display.height ||
                    !usable_usage(in.hudless.usage))) {
        LogOnce("the HUD-less colour is not the presented colour's size, format or usage: frames "
                "are made without it");
        hudless = false;
    }
    const f32 max_luminance =
        in.pq ? (std::isfinite(in.max_luminance_nits) && in.max_luminance_nits > 0.0f
                     ? in.max_luminance_nits
                     : 1000.0f)
              : 1.0f;

    if (!EnsurePasses()) {
        Count(ReasonUnusable);
        return false;
    }

    // The display images: (re)made on a size or format change, which is a new history.
    bool size_change = false;
    bool fresh = false;
    if (!picture || picture->size.width != display.width ||
        picture->size.height != display.height || picture->color_format != color.format) {
        size_change = picture != nullptr;
        const VkFormat output_format = PickOutputFormat(color.format, in.pq);
        try {
            picture = MakePicture(display, color.format, output_format);
        } catch (const vk::Exception& exception) {
            picture.reset();
            Fail("image creation", exception.what());
            Count(ReasonUnusable);
            return false;
        }
        fresh = true;
        has_previous = false;
        parity = 0;
    }
    last_display = display;
    const std::shared_ptr<Picture> picture_images = picture;
    Picture& p = *picture_images;
    keepalive.push_back(picture_images);

    // Is there an interval to interpolate: this present prepared, the previous one kept, nothing
    // reset in between.
    const std::array<u32, 4> rect{color.x, color.y, color.width, color.height};
    const bool prepared_here = prepared.valid && prepared.present == in.present && prepared.scene;
    {
        // The context line: with new images, and again whenever the prepared scene's depth
        // direction, camera or motion changes.
        const u32 state = prepared_here ? SceneState(prepared.depth_inverted,
                                                     prepared.camera_valid, prepared.has_motion)
                                        : logged_context_state;
        if (fresh || state != logged_context_state) {
            logged_context_state = state;
            LOG_INFO(Render_Vulkan,
                     "[nvn] fsr3 fg: context {}x{} (picture {}x{} at {},{}), colour format {}, "
                     "output format {}, {}{}; scene {}x{}, {} depth, camera {}, motion {}",
                     display.width, display.height, color.width, color.height, color.x, color.y,
                     static_cast<u32>(color.format), static_cast<u32>(p.output_format),
                     in.pq ? fmt::format("HDR10 PQ ({} nits)", max_luminance)
                           : std::string{"SDR"},
                     hudless ? ", HUD-less colour attached" : "", prepared.render.width,
                     prepared.render.height, prepared.depth_inverted ? "reversed" : "forward",
                     prepared.camera_valid ? "from the scene" : "typical",
                     prepared.has_motion ? "given" : "zero");
        }
    }
    const bool mode_change = in.pq != last_pq || max_luminance != last_max_luminance ||
                             hudless != last_hudless || rect != last_rect;
    Reason reason = ReasonMade;
    if (size_change) {
        reason = ReasonSizeChange;
    } else if (!has_previous) {
        reason = ReasonFirstFrame;
    } else if (!prepared_here) {
        reason = ReasonNotPrepared;
    } else if (in.present != last_present + 1) {
        reason = ReasonPresentGap;
    } else if (in.reset || prepared.reset || mode_change) {
        reason = ReasonReset;
    } else if (p.flow_width[0] > prepared.scene->size.width ||
               p.flow_height[0] > prepared.scene->size.height) {
        // The scene images were made before this display size was known (the next Prepare
        // makes them large enough for its flow grid).
        reason = ReasonSizeChange;
    }
    const bool interpolate = reason == ReasonMade;
    const std::shared_ptr<Scene> scene_images = prepared_here ? prepared.scene : nullptr;
    if (scene_images) {
        keepalive.push_back(scene_images);
    }

    const s32 uw = static_cast<s32>(display.width);
    const s32 uh = static_cast<s32>(display.height);
    const VkExtent2D render = prepared_here ? prepared.render : VkExtent2D{1, 1};
    const u32 transfer_function = in.pq ? 1u : 0u;

    // cbFI, as ffxFrameInterpolationDispatch fills it.
    FiConstants k{};
    k.render_size = {static_cast<s32>(render.width), static_cast<s32>(render.height)};
    k.display_size = {uw, uh};
    k.display_size_rcp = {1.0f / static_cast<f32>(uw), 1.0f / static_cast<f32>(uh)};
    k.camera_near = prepared.camera_near;
    k.camera_far = prepared.camera_far;
    k.upscaler_target_size = {uw, uh};
    k.mode = 0;
    k.reset = interpolate ? 0 : 1;
    k.device_to_view_depth = prepared.device_to_view_depth;
    k.delta_time = in.frame_time_ms;
    k.hudless_attached_factor = hudless ? 1 : 0;
    k.distortion_field_size = {1, 1};
    // GetOpticalFlowSize() reads this back as (1 / scale) / block size: the flow runs over the
    // whole display image, and the scale turns its luma-pixel vectors into UV motion.
    k.optical_flow_scale = {1.0f / static_cast<f32>(uw), 1.0f / static_cast<f32>(uh)};
    k.optical_flow_block_size = static_cast<s32>(OF_BLOCK_SIZE);
    k.dispatch_flags = 0;
    // The scene images' size: the disocclusion mask is sampled at uv * render / max render.
    if (scene_images) {
        k.max_render_size = {static_cast<s32>(scene_images->size.width),
                             static_cast<s32>(scene_images->size.height)};
    } else {
        k.max_render_size = k.render_size;
    }
    k.optical_flow_half_res_mode = 0;
    k.num_instances = 1;
    k.interpolation_rect_base = {static_cast<s32>(color.x), static_cast<s32>(color.y)};
    k.interpolation_rect_size = {static_cast<s32>(color.width), static_cast<s32>(color.height)};
    k.debug_bar_color = {};
    k.back_buffer_transfer_function = transfer_function;
    k.min_max_luminance = {0.0f, max_luminance};
    k.tan_half_fov = prepared.tan_half_fov;
    k.pad1 = 0;
    k.jitter = prepared.jitter;
    k.motion_vector_scale = prepared.motion_scale;
    if (Debug() != DebugView::None && frame_counter % 60 == 0) {
        // (The frame index since the reset is the GPU's counter, which the setup pass moves:
        // the CPU's view of it is "made" (counter + 1, or 0 on a scene change) vs "reset".)
        LOG_INFO(Render_Vulkan,
                 "[nvn] fsr3 fg: cbFI: render {}x{} max render {}x{} display {}x{} rect {},{} "
                 "{}x{} deviceToViewDepth {} {} {} {} jitter {} {} motionVectorScale {} {} "
                 "tanHalfFOV {} reset {} ({}) of frame index {} prepares for this present {}",
                 k.render_size[0], k.render_size[1], k.max_render_size[0], k.max_render_size[1],
                 k.display_size[0], k.display_size[1], k.interpolation_rect_base[0],
                 k.interpolation_rect_base[1], k.interpolation_rect_size[0],
                 k.interpolation_rect_size[1], k.device_to_view_depth[0],
                 k.device_to_view_depth[1], k.device_to_view_depth[2], k.device_to_view_depth[3],
                 k.jitter[0], k.jitter[1], k.motion_vector_scale[0], k.motion_vector_scale[1],
                 k.tan_half_fov, k.reset, interpolate ? "made" : "not made", of_frame_index,
                 prepared_here ? prepares_this_present : 0u);
    }

    // The two inpainting pyramids downsample different rectangles: the game vector field's at the
    // render size, the frame's at the display size.
    const SpdSetup game_spd = SpdFor(render.width, render.height);
    const SpdSetup frame_spd = SpdFor(display.width, display.height);
    const PyramidConstants game_pyramid{
        .mips = (std::min)(game_spd.mips, p.pyramid_levels),
        .num_work_groups = game_spd.groups_x * game_spd.groups_y,
        .work_group_offset = {0, 0},
    };
    const PyramidConstants frame_pyramid{
        .mips = (std::min)(frame_spd.mips, p.pyramid_levels),
        .num_work_groups = frame_spd.groups_x * frame_spd.groups_y,
        .work_group_offset = {0, 0},
    };

    // cbOF: a history that is not interpolated from is a reset of the flow too.
    of_frame_index = interpolate ? of_frame_index + 1 : 0;
    const OfConstants of{
        .input_luma_resolution = {uw, uh},
        .pyramid_level = 0,
        .pyramid_level_count = OF_LEVELS,
        .frame_index = of_frame_index,
        .back_buffer_transfer_function = transfer_function,
        .min_max_luminance = {0.0f, max_luminance},
    };
    // The luminance pyramid hard-codes six mips; the four ffx_opticalflow.cpp asks ffxSpdSetup for
    // are not read, its work group count is.
    const SpdSetup luma_spd = SpdFor(display.width, display.height);
    const OfSpdConstants of_spd{
        .mips = 4,
        .num_work_groups = luma_spd.groups_x * luma_spd.groups_y,
        .work_group_offset = {0, 0},
        .num_work_groups_pyramid = luma_spd.groups_x * luma_spd.groups_y,
        .pad = {},
    };

    // The constants of this present in one buffer that lives as long as the flight: cbFI, the two
    // pyramid blocks, cbOF once for the passes before the flow pyramid and once a level, cbOF_SPD.
    const VkDeviceSize alignment = (std::max<VkDeviceSize>)(device.GetUniformBufferAlignment(), 16);
    const VkDeviceSize fi_slot = Common::AlignUp(VkDeviceSize{sizeof(FiConstants)}, alignment);
    const VkDeviceSize pyramid_slot =
        Common::AlignUp(VkDeviceSize{sizeof(PyramidConstants)}, alignment);
    const VkDeviceSize of_slot = Common::AlignUp(VkDeviceSize{sizeof(OfConstants)}, alignment);
    const VkDeviceSize at_game_pyramid = fi_slot;
    const VkDeviceSize at_frame_pyramid = at_game_pyramid + pyramid_slot;
    const VkDeviceSize at_of = at_frame_pyramid + pyramid_slot;
    const VkDeviceSize at_of_spd = at_of + (OF_LEVELS + 1) * of_slot;
    const VkDeviceSize uniform_size = at_of_spd + sizeof(OfSpdConstants);
    std::shared_ptr<vk::Buffer> uniform_buffer;
    try {
        uniform_buffer = MakeUniforms(uniform_size);
    } catch (const vk::Exception& exception) {
        Fail("buffer creation", exception.what());
        Count(ReasonUnusable);
        return false;
    }
    if (!uniform_buffer) {
        Fail("buffer creation", "the constants' buffer is not mapped");
        Count(ReasonUnusable);
        return false;
    }
    {
        u8* const mapped = uniform_buffer->Mapped().data();
        std::memcpy(mapped, &k, sizeof(k));
        std::memcpy(mapped + at_game_pyramid, &game_pyramid, sizeof(game_pyramid));
        std::memcpy(mapped + at_frame_pyramid, &frame_pyramid, sizeof(frame_pyramid));
        std::memcpy(mapped + at_of, &of, sizeof(of));
        for (u32 level = 0; level < OF_LEVELS; ++level) {
            OfConstants level_constants = of;
            level_constants.pyramid_level = level;
            std::memcpy(mapped + at_of + (level + 1) * of_slot, &level_constants,
                        sizeof(level_constants));
        }
        std::memcpy(mapped + at_of_spd, &of_spd, sizeof(of_spd));
        uniform_buffer->Flush();
    }
    keepalive.push_back(uniform_buffer);
    const VkBuffer uniforms = **uniform_buffer;
    const Bound cb_fi{.buffer = uniforms, .offset = 0, .size = sizeof(FiConstants)};
    const Bound cb_game_pyramid{
        .buffer = uniforms, .offset = at_game_pyramid, .size = sizeof(PyramidConstants)};
    const Bound cb_frame_pyramid{
        .buffer = uniforms, .offset = at_frame_pyramid, .size = sizeof(PyramidConstants)};
    const auto cb_of = [&](u32 slot) {
        return Bound{
            .buffer = uniforms, .offset = at_of + slot * of_slot, .size = sizeof(OfConstants)};
    };
    const Bound cb_of_spd{.buffer = uniforms, .offset = at_of_spd, .size = sizeof(OfSpdConstants)};
    const Bound counters{.buffer = *p.counters, .offset = 0, .size = COUNTERS_BYTES};

    // What the game and the present path wrote (and our last copy) before the first pass.
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                        MemoryBarrier(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                          VK_ACCESS_TRANSFER_READ_BIT |
                                          VK_ACCESS_TRANSFER_WRITE_BIT));
    if (fresh) {
        std::vector<VkImage> images{
            *p.luma[0].image,         *p.luma[1].image,
            *p.flow_vector.image,     *p.flow_confidence.image,
            *p.scd_histogram.image,   *p.scd_previous_histogram.image,
            *p.scd_temp.image,        *p.scd_output.image,
            *p.inpainting_pyramid.image, *p.distortion_field.image,
            *p.previous_color.image,  *p.output.image,
        };
        for (const auto& levels : p.flow) {
            for (const Texture& texture : levels) {
                images.push_back(*texture.image);
            }
        }
        for (const Texture* texture :
             {&p.work, &p.debug_interpolated, &p.debug_final, &p.debug_mosaic}) {
            if (texture->image) {
                images.push_back(*texture->image);
            }
        }
        InitializeImages(cmd, images);
        cmd.FillBuffer(*p.counters, 0, COUNTERS_BYTES, 0);
    }
    if (!interpolate) {
        // A reset (ffx_opticalflow.cpp): the scene change detector's history belongs to a scene
        // that is gone.
        for (const Texture* texture :
             {&p.scd_histogram, &p.scd_previous_histogram, &p.scd_temp, &p.scd_output}) {
            cmd.ClearColorImage(*texture->image, VK_IMAGE_LAYOUT_GENERAL, VkClearColorValue{},
                                ALL_LEVELS);
        }
        if (!scene_images) {
            // No scene for the setup pass (below) to run over: its reset of the counters, the
            // frame index since the reset and the downsamplers' counter, by hand.
            cmd.FillBuffer(*p.counters, 0, COUNTERS_BYTES, 0);
        }
    } else {
        // The made frame's estimated depth, nearest wins: it starts at the far plane's bits.
        VkClearColorValue value{};
        value.uint32[0] = prepared.depth_inverted ? 0u : 0x3f800000u; // 0.0f : 1.0f
        cmd.ClearColorImage(*scene_images->reconstructed_interpolated_depth.image,
                            VK_IMAGE_LAYOUT_GENERAL, value, ALL_LEVELS);
    }
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                        MemoryBarrier(VK_ACCESS_TRANSFER_WRITE_BIT,
                                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT));

    const auto tex = [](const Texture& texture) { return Bound{.view = *texture.view}; };
    const auto level = [](const Texture& texture, u32 index) {
        if (texture.levels.empty()) {
            return Bound{.view = *texture.view};
        }
        return Bound{.view = *texture.levels[(std::min)(
                         index, static_cast<u32>(texture.levels.size() - 1))]};
    };
    // HUD-less mode (ffx_frameinterpolation.cpp with a HUD-less colour attached): the HUD-less
    // colour is the interpolation source, the flow's input and the next interval's start; the
    // presented frame is the "present backbuffer" the inpainting pass takes the HUD from.
    const SinkDlss::Image& source_image = hudless ? in.hudless : color;
    const Bound source{.view = source_image.view};
    const Bound presented{.view = color.view};
    const u32 cur = parity;
    const u32 prev = parity ^ 1;

    // The debug view's tools (EDEN_NVN_FG_DEBUG) and the whole-image copy.
    const bool debug_images = static_cast<bool>(p.debug_final.image);
    const bool mosaic = Debug() == DebugView::Mosaic && debug_images;
    const bool mosaic2 = Debug() == DebugView::Mosaic2 && debug_images;
    const bool mosaic3 = Debug() == DebugView::Mosaic3 && debug_images;
    const bool probe = Debug() == DebugView::Probe && debug_images;
    const VkImageSubresourceLayers color_layer{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .mipLevel = 0,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
    const VkImageCopy whole_copy{
        .srcSubresource = color_layer,
        .srcOffset{0, 0, 0},
        .dstSubresource = color_layer,
        .dstOffset{0, 0, 0},
        .extent{display.width, display.height, 1},
    };
    // A whole display-size image into a rectangle of the output (both in GENERAL).
    const auto blit_into_output = [&](VkImage image, s32 x0, s32 y0, s32 x1, s32 y1) {
        VkImageBlit region{};
        region.srcSubresource = color_layer;
        region.srcOffsets[0] = VkOffset3D{0, 0, 0};
        region.srcOffsets[1] = VkOffset3D{uw, uh, 1};
        region.dstSubresource = color_layer;
        region.dstOffsets[0] = VkOffset3D{x0, y0, 0};
        region.dstOffsets[1] = VkOffset3D{x1, y1, 1};
        cmd.BlitImage(image, VK_IMAGE_LAYOUT_GENERAL, *p.output.image, VK_IMAGE_LAYOUT_GENERAL,
                      region, VK_FILTER_LINEAR);
    };

    // ---- the optical flow over this colour and the previous one ----
    {
        // Two pixels across and down a thread, 16x16 threads a group.
        const std::array bound{source, level(p.luma[cur], 0), cb_of(0)};
        Dispatch(cmd, PassOfPrepareLuma, bound, Groups(Groups(display.width, 2), 16),
                 Groups(Groups(display.height, 2), 16));
    }
    {
        const std::array bound{level(p.luma[cur], 0), level(p.luma[cur], 1),
                               level(p.luma[cur], 2), level(p.luma[cur], 3),
                               level(p.luma[cur], 4), level(p.luma[cur], 5),
                               level(p.luma[cur], 6), cb_of(0),
                               cb_of_spd};
        Dispatch(cmd, PassOfLuminancePyramid, bound, luma_spd.groups_x, luma_spd.groups_y);
    }
    {
        // Scene change detection: a 3x3 grid of strata, four pixels a thread across, 128 rows a
        // thread column down (32x8 threads a group, 16 groups down), then one dispatch comparing
        // the histograms with the last frame's.
        const u32 strata_width = display.width / 3;
        const std::array bound{tex(p.luma[cur]), tex(p.scd_histogram), cb_of(0)};
        Dispatch(cmd, PassOfScdHistogram, bound, Groups(Groups(strata_width, 4), 32), 16, 3 * 3);
    }
    {
        const std::array bound{tex(p.scd_histogram), tex(p.scd_previous_histogram),
                               tex(p.scd_temp), tex(p.scd_output), cb_of(0)};
        Dispatch(cmd, PassOfScdDivergence, bound, 3 * 3, 3);
    }
    if (interpolate) {
        // The search walks the pyramid from the coarsest level down; the two flow images swap
        // roles at every level (the search writes A, the filter reads A and writes B, the scale
        // reads B and seeds the next level's A) and every frame, as ffx_opticalflow.cpp indexes
        // them (isOddFrame != isOddLevel).
        for (s32 l = static_cast<s32>(OF_LEVELS) - 1; l >= 0; --l) {
            const u32 lv = static_cast<u32>(l);
            const u32 a = (cur ^ lv) & 1u;
            const u32 b = a ^ 1u;
            const u32 luma_w = (std::max)(display.width >> lv, 1u);
            const u32 luma_h = (std::max)(display.height >> lv, 1u);
            {
                // 64 threads a group over 16x16 luma pixels (2x2 flow blocks).
                const std::array bound{level(p.luma[cur], lv), level(p.luma[prev], lv),
                                       tex(p.flow[a][lv]), tex(p.scd_output), cb_of(lv + 1)};
                Dispatch(cmd, PassOfSearch, bound, Groups(luma_w, 16), Groups(luma_h, 16));
            }
            {
                // At the bottom the filter writes the flow the interpolation reads.
                const Bound output = lv == 0 ? tex(p.flow_vector) : tex(p.flow[b][lv]);
                const std::array bound{tex(p.flow[a][lv]), output, cb_of(lv + 1)};
                Dispatch(cmd, PassOfFilter, bound, Groups(p.flow_width[lv], 16),
                         Groups(p.flow_height[lv], 4));
            }
            if (lv > 0) {
                const std::array bound{level(p.luma[cur], lv), level(p.luma[prev], lv),
                                       tex(p.flow[b][lv]), tex(p.flow[b][lv - 1]),
                                       tex(p.scd_output), cb_of(lv + 1)};
                Dispatch(cmd, PassOfScale, bound, Groups(p.flow_width[lv - 1], 4),
                         Groups(p.flow_height[lv - 1], 4));
            }
        }
    }

    // ---- frame interpolation: one made frame, at the midpoint ----
    if (scene_images) {
        const Scene& s = *scene_images;
        // The setup zeroes both vector fields and the disocclusion mask over the scene images and
        // moves the frame counter the interpolation reads (to 0 on a reset): it runs on a reset
        // too. Over the whole images, which also covers the flow grid where it is wider than
        // the render size.
        const std::array bound{tex(p.scd_output), tex(s.game_mv_x), tex(s.game_mv_y),
                               tex(s.of_mv_x),    tex(s.of_mv_y),   tex(s.disocclusion_mask),
                               counters,          cb_fi};
        Dispatch(cmd, PassFiSetup, bound, Groups(s.size.width, 8), Groups(s.size.height, 8));
    }
    if (interpolate) {
        const Scene& s = *scene_images;
        const u32 render_x = Groups(render.width, 8);
        const u32 render_y = Groups(render.height, 8);
        const u32 display_x = Groups(display.width, 8);
        const u32 display_y = Groups(display.height, 8);
        const auto pyramid = [&](u32 index) { return level(p.inpainting_pyramid, index); };
        {
            const std::array bound{tex(s.dilated_motion), tex(s.dilated_depth), source,
                                   tex(p.distortion_field),
                                   tex(s.reconstructed_interpolated_depth), cb_fi};
            Dispatch(cmd,
                     prepared.depth_inverted ? PassFiReconstructPreviousDepth
                                             : PassFiReconstructPreviousDepthZfwd,
                     bound, render_x, render_y);
        }
        {
            const std::array bound{tex(s.dilated_motion),    tex(s.dilated_depth),
                                   tex(p.previous_color),    source,
                                   tex(p.distortion_field),  tex(s.game_mv_x),
                                   tex(s.game_mv_y),         cb_fi};
            Dispatch(cmd, PassFiGameMotionVectorField, bound, render_x, render_y);
        }
        {
            const std::array bound{tex(s.game_mv_x), tex(s.game_mv_y), counters,
                                   pyramid(0),       pyramid(1),       pyramid(2),
                                   pyramid(3),       pyramid(4),       pyramid(5),
                                   pyramid(6),       pyramid(7),       pyramid(8),
                                   pyramid(9),       pyramid(10),      pyramid(11),
                                   pyramid(12),      cb_fi,            cb_game_pyramid};
            Dispatch(cmd, PassFiGameVectorFieldPyramid, bound, game_spd.groups_x,
                     game_spd.groups_y);
        }
        {
            // The flow's own grid, 8x8 blocks a group. The SDK truncates display / 8, losing the
            // last partial block; this rounds up, so the field covers the whole flow image.
            const std::array bound{tex(p.flow_vector),    tex(p.flow_confidence),
                                   tex(s.dilated_depth),  tex(p.previous_color),
                                   source,                tex(s.of_mv_x),
                                   tex(s.of_mv_y),        cb_fi};
            Dispatch(cmd, PassFiOpticalFlowVectorField, bound, Groups(p.flow_width[0], 8),
                     Groups(p.flow_height[0], 8));
        }
        {
            const std::array bound{tex(s.game_mv_x),
                                   tex(s.game_mv_y),
                                   tex(s.reconstructed_previous_depth),
                                   tex(s.dilated_depth),
                                   tex(s.reconstructed_interpolated_depth),
                                   tex(p.inpainting_pyramid),
                                   tex(p.distortion_field),
                                   tex(s.disocclusion_mask),
                                   cb_fi};
            Dispatch(cmd,
                     prepared.depth_inverted ? PassFiDisocclusionMask : PassFiDisocclusionMaskZfwd,
                     bound, render_x, render_y);
        }
        {
            // The frame; where it could not decide a colour it leaves a weight in the alpha for
            // the inpainting below. Outside the interpolation rectangle it is the interpolation
            // source's pixel.
            const std::array bound{tex(s.game_mv_x),         tex(s.game_mv_y),
                                   tex(s.of_mv_x),           tex(s.of_mv_y),
                                   tex(p.previous_color),    source,
                                   tex(s.disocclusion_mask), tex(p.inpainting_pyramid),
                                   counters,                 tex(p.work),
                                   cb_fi};
            Dispatch(cmd, PassFiInterpolate, bound, display_x, display_y);
            if (probe) {
                // EDEN_NVN_FG_DEBUG=probe: the same bindings and constants, binding 9 the debug
                // image.
                std::array probe_bound = bound;
                probe_bound[9] = tex(p.debug_mosaic);
                Dispatch(cmd, PassProbe, probe_bound, display_x, display_y);
            }
        }
        if (mosaic || mosaic2) {
            // The interpolation pass's output as it is before the inpainting changes it in place.
            cmd.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                MemoryBarrier(VK_ACCESS_SHADER_WRITE_BIT,
                                              VK_ACCESS_TRANSFER_READ_BIT |
                                                  VK_ACCESS_TRANSFER_WRITE_BIT));
            cmd.CopyImage(*p.work.image, VK_IMAGE_LAYOUT_GENERAL, *p.debug_interpolated.image,
                          VK_IMAGE_LAYOUT_GENERAL, whole_copy);
            cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                MemoryBarrier(VK_ACCESS_TRANSFER_WRITE_BIT,
                                              VK_ACCESS_SHADER_READ_BIT |
                                                  VK_ACCESS_SHADER_WRITE_BIT));
        }
        {
            const std::array bound{tex(p.work),   counters,    pyramid(0),  pyramid(1),
                                   pyramid(2),    pyramid(3),  pyramid(4),  pyramid(5),
                                   pyramid(6),    pyramid(7),  pyramid(8),  pyramid(9),
                                   pyramid(10),   pyramid(11), pyramid(12), cb_fi,
                                   cb_frame_pyramid};
            Dispatch(cmd, PassFiInpaintingPyramid, bound, frame_spd.groups_x, frame_spd.groups_y);
        }
        {
            // Binding 2 is the presented frame, 3 the interpolation source: the same image unless
            // a HUD-less colour is attached, when the presented frame's HUD is laid over the made
            // frame where the two differ.
            const std::array bound{tex(p.scd_output), tex(p.inpainting_pyramid), presented, source,
                                   tex(p.work), cb_fi};
            Dispatch(cmd, PassFiInpainting, bound, display_x, display_y);
        }
        {
            // The alpha AMD leaves behind is the inpainting weight (the inpainting pass stores
            // alpha 1 only where it changed a pixel). The made frame is shown like the game's
            // own, so it is made opaque (nvn_fsr3_fi_finish.comp).
            const std::array bound{tex(p.work)};
            const std::array<u32, 2> size{display.width, display.height};
            cmd.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *passes[PassFinish].pipeline);
            cmd.PushConstants(*passes[PassFinish].layout, VK_SHADER_STAGE_COMPUTE_BIT, size);
            Dispatch(cmd, PassFinish, bound, display_x, display_y);
        }
        if (mosaic2 || mosaic3) {
            // EDEN_NVN_FG_DEBUG=mosaic2 / mosaic3, drawn into debug_mosaic
            // (nvn_fsr3_fi_debug.comp). Binding 0 takes the float images, bindings 2 and 3 the
            // R32_UINT ones; the binding a view does not read gets a valid image of its kind.
            const s32 half_w = uw / 2;
            const s32 half_h = uh / 2;
            const s32 quarter_w = half_w / 2;
            const auto draw = [&](const Texture& texture, const Texture& texture_u,
                                  const Texture& texture_u2, s32 mip, DebugMode mode, f32 scale,
                                  f32 bias, s32 x0, s32 y0, s32 x1, s32 y1) {
                const std::array bound{tex(texture), tex(p.debug_mosaic), tex(texture_u),
                                       tex(texture_u2)};
                const DebugDrawConstants constants{
                    .offset = {x0, y0},
                    .size = {static_cast<u32>(x1 - x0), static_cast<u32>(y1 - y0)},
                    .level = mip,
                    .mode = mode,
                    .scale = scale,
                    .bias = bias,
                };
                cmd.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *passes[PassDebugDraw].pipeline);
                cmd.PushConstants(*passes[PassDebugDraw].layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                  constants);
                Dispatch(cmd, PassDebugDraw, bound, Groups(static_cast<u32>(x1 - x0), 8),
                         Groups(static_cast<u32>(y1 - y0), 8));
            };
            const Texture& u_x = s.game_mv_x; // the default R32_UINT images
            const Texture& u_y = s.game_mv_y;
            if (mosaic2) {
                // The inpainting weight, the inpainting pyramid's colour and validity, the final
                // frame.
                const s32 mip3 = static_cast<s32>((std::min)(3u, p.pyramid_levels - 1));
                draw(p.debug_interpolated, u_x, u_y, 0, DebugAlpha, 1.0f, 0.0f, 0, 0, half_w,
                     half_h);
                draw(p.inpainting_pyramid, u_x, u_y, 0, DebugColor, 1.0f, 0.0f, half_w, 0, uw,
                     half_h);
                draw(p.inpainting_pyramid, u_x, u_y, 0, DebugAlpha, 1.0f, 0.0f, 0, half_h,
                     quarter_w, uh);
                draw(p.inpainting_pyramid, u_x, u_y, mip3, DebugAlpha, 1.0f, 0.0f, quarter_w,
                     half_h, half_w, uh);
                draw(p.work, u_x, u_y, 0, DebugColor, 1.0f, 0.0f, half_w, half_h, uw, uh);
            } else {
                // The scene side. Depths: sqrt(depth * 30), so reversed 0 .. 0.033 spans black to
                // white. Vectors (UV): 0.5 + v * 10, so 5% of the screen is a full swing.
                constexpr f32 depth_scale = 30.0f;
                constexpr f32 vector_scale = 10.0f;
                draw(s.dilated_depth, u_x, u_y, 0, DebugRedSqrt, depth_scale, 0.0f, 0, 0, half_w,
                     half_h);
                draw(s.dilated_depth, s.reconstructed_interpolated_depth, u_y, 0,
                     DebugUintFloatSqrt, depth_scale, 0.0f, half_w, 0, half_w + quarter_w,
                     half_h);
                draw(s.dilated_depth, s.reconstructed_previous_depth, u_y, 0, DebugUintFloatSqrt,
                     depth_scale, 0.0f, half_w + quarter_w, 0, uw, half_h);
                draw(s.disocclusion_mask, u_x, u_y, 0, DebugRedGreen, 1.0f, 0.0f, 0, half_h,
                     half_w, uh);
                draw(s.dilated_depth, s.game_mv_x, s.game_mv_y, 0, DebugVectorField,
                     vector_scale, 0.0f, half_w, half_h, half_w + quarter_w, uh);
                draw(s.dilated_motion, u_x, u_y, 0, DebugRedGreen, vector_scale, 0.5f,
                     half_w + quarter_w, half_h, uw, uh);
            }
        }
        // The frame in the presented format.
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0,
                            MemoryBarrier(VK_ACCESS_SHADER_WRITE_BIT,
                                          VK_ACCESS_TRANSFER_READ_BIT |
                                              VK_ACCESS_TRANSFER_WRITE_BIT));
        blit_into_output(mosaic2 || mosaic3 || probe ? *p.debug_mosaic.image : *p.work.image, 0,
                         0, uw, uh);
        if (mosaic) {
            // EDEN_NVN_FG_DEBUG=mosaic: the stages, each the whole picture at half size. The
            // previous colour is still the interval's start (its copy comes below).
            cmd.CopyImage(*p.work.image, VK_IMAGE_LAYOUT_GENERAL, *p.debug_final.image,
                          VK_IMAGE_LAYOUT_GENERAL, whole_copy);
            cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                MemoryBarrier(VK_ACCESS_TRANSFER_WRITE_BIT,
                                              VK_ACCESS_TRANSFER_READ_BIT |
                                                  VK_ACCESS_TRANSFER_WRITE_BIT));
            const s32 half_w = uw / 2;
            const s32 half_h = uh / 2;
            blit_into_output(color.image, 0, 0, half_w, half_h);
            blit_into_output(*p.previous_color.image, half_w, 0, uw, half_h);
            blit_into_output(*p.debug_interpolated.image, 0, half_h, half_w, uh);
            blit_into_output(*p.debug_final.image, half_w, half_h, uw, uh);
        }
    }

    // This colour becomes the next interval's start (both happen once a present, made or not).
    // (The passes' and the mosaic's reads of the previous colour end before the copy overwrites
    // it: the stages.)
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                        MemoryBarrier(VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT));
    cmd.CopyImage(source_image.image, VK_IMAGE_LAYOUT_GENERAL, *p.previous_color.image,
                  VK_IMAGE_LAYOUT_GENERAL, whole_copy);
    if (Debug() == DebugView::Source) {
        // EDEN_NVN_FG_DEBUG=source: the output is this present's colour as given, every present
        // (a blit: the output's format may differ from the colour's).
        blit_into_output(color.image, 0, 0, uw, uh);
    }
    // The output's writes before the caller's transfer read; the copy before the next present's
    // passes.
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                        MemoryBarrier(VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                      VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT));

    parity = prev;
    has_previous = true;
    last_present = in.present;
    last_rect = rect;
    last_pq = in.pq;
    last_max_luminance = max_luminance;
    last_hudless = hudless;
    Count(reason);
    return interpolate || Debug() == DebugView::Source;
}

bool SinkFsr3Fi::Enabled() {
    return Settings::NvnFrameGenFsr3();
}

std::shared_ptr<SinkFsr3Fi> SinkFsr3Fi::Create(const Device& device, MemoryAllocator& allocator) {
    if (!DeviceSupported(device)) {
        LogOnce("AMD FSR 3.1 frame generation cannot run on this device (push descriptors, a "
                "storage format, formatless storage image reads or the compute subgroup "
                "arithmetic / quad operations are missing); no frames are made");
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
    std::shared_ptr<SinkFsr3Fi> created;
    try {
        created = std::make_shared<SinkFsr3Fi>(device, allocator);
    } catch (const vk::Exception& exception) {
        LogOnce(std::string{"AMD FSR 3.1 frame generation could not start ("} + exception.what() +
                "); no frames are made");
        return nullptr;
    }
    registry.instances.emplace_back(&allocator, created);
    return created;
}

SinkFsr3Fi::SinkFsr3Fi(const Device& device, MemoryAllocator& allocator)
    : impl{std::make_unique<Impl>(device, allocator)} {}

SinkFsr3Fi::~SinkFsr3Fi() {
    // The images live on in the flights that use them; the pipelines and the sampler may still be
    // bound by one in progress.
    if (impl && !impl->passes.empty()) {
        void(impl->device.GetLogical().WaitIdle());
    }
}

bool SinkFsr3Fi::Prepare(vk::CommandBuffer cmd, const SceneInputs& in,
                         std::vector<std::shared_ptr<void>>& keepalive) {
    return impl->Prepare(cmd, in, keepalive);
}

bool SinkFsr3Fi::Generate(vk::CommandBuffer cmd, const PresentInputs& in,
                          std::vector<std::shared_ptr<void>>& keepalive) {
    return impl->Generate(cmd, in, keepalive);
}

VkImage SinkFsr3Fi::OutputImage() const {
    const std::scoped_lock lock{impl->mutex};
    return impl->picture ? *impl->picture->output.image : VkImage{VK_NULL_HANDLE};
}

VkFormat SinkFsr3Fi::OutputFormat() const {
    const std::scoped_lock lock{impl->mutex};
    return impl->picture ? impl->picture->output_format : VK_FORMAT_UNDEFINED;
}

bool SinkFsr3Fi::Failed() const noexcept {
    return impl->failed;
}

} // namespace Vulkan::Nvn
