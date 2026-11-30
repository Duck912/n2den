// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/settings_common.h"
#include "common/settings_enums.h"
#include "common/settings_input.h"
#include "common/settings_setting.h"

namespace Settings {

const char* TranslateCategory(Settings::Category category);

struct ResolutionScalingInfo {
    u32 up_scale{1};
    u32 down_shift{0};
    f32 up_factor{1.0f};
    f32 down_factor{1.0f};
    bool active{};
    bool downscale{};
    // Upscaler quality modes at 1X: only the game's 3D scene (images up to SCENE_MAX_HEIGHT tall,
    // 720p docked and 540p handheld in Fortune's Weave) is drawn at up_scale >> down_shift; the
    // upscaled picture, UI and everything after it stay at the game's own size.
    bool scene_only{};
    static constexpr u32 SCENE_MAX_HEIGHT = 720;

    // Whether an image of this height follows the scale (always, unless scene_only).
    bool ScalesHeight(u32 height) const {
        return !scene_only || height <= SCENE_MAX_HEIGHT;
    }
    // The scale of the presented picture: 1 when only the scene is scaled.
    f32 OutputFactor() const {
        return scene_only ? 1.0f : up_factor;
    }
    u32 OutputScaleUp(u32 value) const {
        return scene_only ? value : ScaleUp(value);
    }

    s32 ScaleUp(s32 value) const {
        if (value == 0) {
            return 0;
        }
        return (std::max)((value * static_cast<s32>(up_scale)) >> static_cast<s32>(down_shift), 1);
    }

    u32 ScaleUp(u32 value) const {
        if (value == 0U) {
            return 0U;
        }
        return (std::max)((value * up_scale) >> down_shift, 1U);
    }
};

#ifndef CANNOT_EXPLICITLY_INSTANTIATE
// Instantiate the classes elsewhere (settings.cpp) to reduce compiler/linker work
// TODO(crueter): Move new enums here
#define SETTING(TYPE, RANGED) extern template class Setting<TYPE, RANGED>
#define SWITCHABLE(TYPE, RANGED) extern template class SwitchableSetting<TYPE, RANGED>

SETTING(AudioEngine, false);
SETTING(bool, false);
SETTING(int, false);
SETTING(s32, false);
SETTING(std::string, false);
SETTING(std::string, false);
SETTING(u16, false);
SWITCHABLE(AnisotropyMode, true);
SWITCHABLE(AntiAliasing, false);
SWITCHABLE(AspectRatio, true);
SWITCHABLE(AstcDecodeMode, true);
SWITCHABLE(AstcRecompression, true);
SWITCHABLE(AudioMode, true);
SWITCHABLE(CpuBackend, true);
SWITCHABLE(CpuAccuracy, true);
SWITCHABLE(FullscreenMode, true);
SWITCHABLE(GpuAccuracy, true);
SWITCHABLE(Language, true);
SWITCHABLE(MemoryLayout, true);
SWITCHABLE(NvdecEmulation, false);
SWITCHABLE(Region, true);
SWITCHABLE(RendererBackend, true);
SWITCHABLE(ScalingFilter, false);
SWITCHABLE(SpirvOptimizeMode, true);
SWITCHABLE(TimeZone, true);
SETTING(VSyncMode, true);
SWITCHABLE(bool, false);
SWITCHABLE(int, false);
SWITCHABLE(int, true);
SWITCHABLE(s64, false);
SWITCHABLE(u16, true);
SWITCHABLE(u32, false);
SWITCHABLE(u8, false);
SWITCHABLE(u8, true);

// Used in UISettings
// TODO see if we can move this to uisettings.h
SWITCHABLE(ConfirmStop, true);

#undef SETTING
#undef SWITCHABLE
#endif

/**
 * The InputSetting class allows for getting a reference to either the global or custom members.
 * This is required as we cannot easily modify the values of user-defined types within containers
 * using the SetValue() member function found in the Setting class. The primary purpose of this
 * class is to store an array of 10 PlayerInput structs for both the global and custom setting and
 * allows for easily accessing and modifying both settings.
 */
template <typename Type>
class InputSetting final {
public:
    InputSetting() = default;
    explicit InputSetting(Type val) : Setting<Type>(val) {}
    ~InputSetting() = default;
    void SetGlobal(bool to_global) {
        use_global = to_global;
    }
    [[nodiscard]] bool UsingGlobal() const {
        return use_global;
    }
    [[nodiscard]] Type& GetValue(bool need_global = false) {
        if (use_global || need_global) {
            return global;
        }
        return custom;
    }

private:
    bool use_global{true}; ///< The setting's global state
    Type global{};         ///< The setting
    Type custom{};         ///< The custom setting value
};

struct TouchFromButtonMap {
    std::string name;
    std::vector<std::string> buttons;
};

struct Values {
    Linkage linkage{};

    // Applet
    SwitchableSetting<AppletMode> cabinet_applet_mode{linkage, AppletMode::LLE, "cabinet_applet_mode",
                                            Category::LibraryApplet};
    SwitchableSetting<AppletMode> controller_applet_mode{linkage, AppletMode::HLE, "controller_applet_mode",
                                               Category::LibraryApplet};
    Setting<AppletMode> data_erase_applet_mode{linkage, AppletMode::HLE, "data_erase_applet_mode",
                                               Category::LibraryApplet};
    SwitchableSetting<AppletMode> error_applet_mode{linkage, AppletMode::LLE, "error_applet_mode",
                                          Category::LibraryApplet};
    Setting<AppletMode> net_connect_applet_mode{linkage, AppletMode::LLE, "net_connect_applet_mode",
                                                Category::LibraryApplet};
    SwitchableSetting<AppletMode> player_select_applet_mode{
                                                  linkage, AppletMode::LLE, "player_select_applet_mode", Category::LibraryApplet};
    SwitchableSetting<AppletMode> swkbd_applet_mode{linkage, AppletMode::HLE, "swkbd_applet_mode",
                                          Category::LibraryApplet};
    SwitchableSetting<AppletMode> mii_edit_applet_mode{linkage, AppletMode::LLE, "mii_edit_applet_mode",
                                             Category::LibraryApplet};
    SwitchableSetting<AppletMode> web_applet_mode{linkage, AppletMode::HLE, "web_applet_mode",
                                        Category::LibraryApplet};
    Setting<AppletMode> shop_applet_mode{linkage, AppletMode::HLE, "shop_applet_mode",
                                         Category::LibraryApplet};
    SwitchableSetting<AppletMode> photo_viewer_applet_mode{
                                                 linkage, AppletMode::LLE, "photo_viewer_applet_mode", Category::LibraryApplet};
    SwitchableSetting<AppletMode> offline_web_applet_mode{linkage, AppletMode::LLE, "offline_web_applet_mode",
                                                Category::LibraryApplet};
    Setting<AppletMode> login_share_applet_mode{linkage, AppletMode::HLE, "login_share_applet_mode",
                                                Category::LibraryApplet};
    Setting<AppletMode> wifi_web_auth_applet_mode{
                                                  linkage, AppletMode::HLE, "wifi_web_auth_applet_mode", Category::LibraryApplet};
    Setting<AppletMode> my_page_applet_mode{linkage, AppletMode::LLE, "my_page_applet_mode",
                                            Category::LibraryApplet};
    SwitchableSetting<bool> enable_overlay{linkage, false, "enable_overlay", Category::LibraryApplet};

    // Audio
    SwitchableSetting<AudioEngine> sink_id{linkage,
#ifdef __ANDROID__
                                           AudioEngine::Sdl3,
#else
                                           AudioEngine::Auto,
#endif
                                           "output_engine", Category::Audio, Specialization::RuntimeList};
    SwitchableSetting<std::string> audio_output_device_id{
                                                          linkage, "auto", "output_device", Category::Audio, Specialization::RuntimeList};
    SwitchableSetting<std::string> audio_input_device_id{
                                                         linkage, "auto", "input_device", Category::Audio, Specialization::RuntimeList};
    SwitchableSetting<AudioMode, true> sound_index{
                                                   linkage,       AudioMode::Stereo,
                                                   "sound_index", Category::SystemAudio, Specialization::Default, true,
                                                   true};
    SwitchableSetting<u8, true> volume{linkage,
                                       100,
                                       0,
                                       200,
                                       "volume",
                                       Category::Audio,
                                       Specialization::Scalar | Specialization::Percentage,
                                       true,
                                       true};
    Setting<bool, false> audio_muted{
                                     linkage, false, "audio_muted", Category::Audio, Specialization::Default, true, true};
    Setting<bool, false> dump_audio_commands{
                                             linkage, false, "dump_audio_commands", Category::Audio, Specialization::Default, false};

    // Core
    SwitchableSetting<bool> use_multi_core{linkage, true, "use_multi_core", Category::Core};
    SwitchableSetting<MemoryLayout, true> memory_layout_mode{linkage,
                                                             MemoryLayout::Memory_12Gb,
                                                             "memory_layout_mode",
                                                             Category::Core,
                                                             Specialization::Default,
                                                             true};
    SwitchableSetting<bool> use_speed_limit{
                                            linkage, true, "use_speed_limit", Category::Core, Specialization::Paired, true, true};

    SwitchableSetting<u16, true> speed_limit{linkage,
                                             100,
                                             0,
                                             9999,
                                             "speed_limit",
                                             Category::Core,
                                             Specialization::Countable | Specialization::Percentage,
                                             true,
                                             true,
                                             &use_speed_limit};

    SwitchableSetting<u16, true> slow_speed_limit{linkage,
                                             50,
                                             0,
                                             9999,
                                             "slow_speed_limit",
                                             Category::Core,
                                             Specialization::Countable | Specialization::Percentage,
                                             true,
                                             true};

    SwitchableSetting<u16, true> turbo_speed_limit{linkage,
                                             200,
                                             0,
                                             9999,
                                             "turbo_speed_limit",
                                             Category::Core,
                                             Specialization::Countable | Specialization::Percentage,
                                             true,
                                             true};

    // The currently used speed mode.
    Setting<SpeedMode> current_speed_mode{linkage, SpeedMode::Standard, "current_speed_mode", Category::Core, Specialization::Default, false, true};

    SwitchableSetting<bool> sync_core_speed{linkage, false, "sync_core_speed", Category::Core,
                                            Specialization::Default};

    // Cpu
    SwitchableSetting<CpuBackend, true> cpu_backend{linkage,
#ifdef HAS_NCE
                                                    CpuBackend::Nce,
#else
                                                    CpuBackend::Dynarmic,
#endif
                                                    CpuBackend::Dynarmic,
#ifdef HAS_NCE
                                                    CpuBackend::Nce,
#else
                                                    CpuBackend::Dynarmic,
#endif
                                                    "cpu_backend",
                                                    Category::Cpu};
    SwitchableSetting<CpuAccuracy, true> cpu_accuracy{linkage, CpuAccuracy::Auto,
                                                      "cpu_accuracy", Category::Cpu};
    // Dynarmic NX2 disk cache of translated blocks (core/arm/dynarmic/jit_block_cache).
    SwitchableSetting<JitCache, true> cpu_jit_cache{linkage, JitCache::TranslationsAndCode,
                                                    "cpu_jit_cache", Category::Cpu};
    // What the boot build puts in that cache before the game starts (needs TranslationsAndCode).
    // The EDEN_JIT_CACHE_REBUILD / _PREBUILD_* environment variables override it (JitBlockCache).
    SwitchableSetting<JitPrecompile, true> cpu_jit_precompile{linkage, JitPrecompile::EntireGame,
                                                              "cpu_jit_precompile", Category::Cpu};
    SwitchableSetting<CpuClock> cpu_clock{linkage,
                                              CpuClock::Normal,
                                              "fast_cpu_time",
                                              Category::System,
                                              Specialization::Default,
                                              true,
                                              true};

    SwitchableSetting<bool> use_custom_cpu_ticks{linkage,
                                                 false,
                                                 "use_custom_cpu_ticks",
                                                 Category::Cpu,
                                                 Specialization::Paired,
                                                 true,
                                                 true};

    SwitchableSetting<u32, true> cpu_ticks{linkage,
                                           16000,
                                           77,
                                           65535,
                                           "cpu_ticks",
                                           Category::Cpu,
                                           Specialization::Countable,
                                           true,
                                           true,
                                           &use_custom_cpu_ticks};

    Setting<bool> cpuopt_page_tables{linkage, true, "cpuopt_page_tables", Category::CpuDebug};
    Setting<bool> cpuopt_block_linking{linkage, true, "cpuopt_block_linking", Category::CpuDebug};
    Setting<bool> cpuopt_return_stack_buffer{linkage, true, "cpuopt_return_stack_buffer",
                                             Category::CpuDebug};
    Setting<bool> cpuopt_fast_dispatcher{linkage, true, "cpuopt_fast_dispatcher",
                                         Category::CpuDebug};
    Setting<bool> cpuopt_context_elimination{linkage, true, "cpuopt_context_elimination",
                                             Category::CpuDebug};
    Setting<bool> cpuopt_const_prop{linkage, true, "cpuopt_const_prop", Category::CpuDebug};
    Setting<bool> cpuopt_misc_ir{linkage, true, "cpuopt_misc_ir", Category::CpuDebug};
    Setting<bool> cpuopt_reduce_misalign_checks{linkage, true, "cpuopt_reduce_misalign_checks",
                                                Category::CpuDebug};
    SwitchableSetting<bool> cpuopt_fastmem{linkage, true, "cpuopt_fastmem", Category::CpuDebug};
    SwitchableSetting<bool> cpuopt_fastmem_exclusives{linkage, true, "cpuopt_fastmem_exclusives",
                                                      Category::CpuDebug};
    Setting<bool> cpuopt_recompile_exclusives{linkage, true, "cpuopt_recompile_exclusives",
                                              Category::CpuDebug};
    Setting<bool> cpuopt_ignore_memory_aborts{linkage, true, "cpuopt_ignore_memory_aborts",
                                              Category::CpuDebug};

    SwitchableSetting<bool> cpuopt_unsafe_host_mmu{linkage,
#if !defined(__APPLE__) && !defined(__linux__) && !defined(__ANDROID__) && !defined(_WIN32)
                                        false,
#else
                                        true,
#endif
                                        "cpuopt_unsafe_host_mmu",
                                        Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_unfuse_fma{linkage, true, "cpuopt_unsafe_unfuse_fma",
                                                     Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_reduce_fp_error{
                                                          linkage, true, "cpuopt_unsafe_reduce_fp_error", Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_ignore_standard_fpcr{
                                                               linkage, true, "cpuopt_unsafe_ignore_standard_fpcr", Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_inaccurate_nan{
                                                         linkage, true, "cpuopt_unsafe_inaccurate_nan", Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_fastmem_check{
                                                        linkage, true, "cpuopt_unsafe_fastmem_check", Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_ignore_global_monitor{
                                                                linkage, true, "cpuopt_unsafe_ignore_global_monitor", Category::CpuUnsafe};

    // Renderer
    SwitchableSetting<RendererBackend, true> renderer_backend{linkage,
#if defined(__sun__) || defined(__managarm__)
        RendererBackend::OpenGL_GLSL,
#else
        RendererBackend::Vulkan,
#endif
        "backend", Category::Renderer};
    SwitchableSetting<u32> vulkan_device{linkage, 0, "vulkan_device", Category::Renderer, Specialization::RuntimeList};
    // Which GPU path runs a Switch 2 game's NVN graphics: nvn-hle, the NVN high-level emulation
    // (the default), or the emulated GPU. Switch 1 programs always use the emulated GPU. Read when
    // the game boots (the NVN hooks and the Vulkan device features depend on it), so it is not
    // runtime modifiable. See ResolveNvnHle().
    SwitchableSetting<GraphicsPath> graphics_path{linkage,
                                                  GraphicsPath::Hle,
                                                  "graphics_path",
                                                  Category::Renderer,
                                                  Specialization::Default,
                                                  true,
                                                  false};
    // NVN-HLE's host graphics API: Vulkan (the default) or Direct3D 12 (experimental; Windows builds
    // with ENABLE_D3D12_NVN only, ignored elsewhere). Read only when NVN-HLE is on, when the
    // renderer is created, so it is not runtime modifiable; EDEN_NVN_RENDERER wins over it. See
    // NvnRendererChoice().
    SwitchableSetting<NvnRenderer> nvn_renderer{linkage,
                                                NvnRenderer::Vulkan,
                                                "nvn_renderer",
                                                Category::Renderer,
                                                Specialization::Default,
                                                true,
                                                false};
    // NVN-HLE: what writes the output of a game's own upscaling network (settings_enums.h
    // NvnUpscaler). Read by the NVN-HLE sink during the game, but a change only applies to the next
    // boot (the sink's DLSS and Streamline start with the game). EDEN_NVN_DLSS,
    // EDEN_NVN_REPLACE_SAME_SIZE_NETWORK and EDEN_NVN_SAME_SIZE_STAGE win over it. See
    // NvnSinkDlss() and the functions after it.
    SwitchableSetting<NvnUpscaler> nvn_upscaler{linkage,
                                                NvnUpscaler::Auto,
                                                "nvn_upscaler",
                                                Category::Renderer,
                                                Specialization::Default,
                                                true,
                                                false};
    // NVN-HLE with nvn_upscaler = Dlss: the 3D scene's share of the output (settings_enums.h
    // NvnDlssQuality), by a built-in patch of the game's code for the builds
    // file_sys/nvn_dlss_scale.h knows; nothing for any other game. The patch is applied when the
    // game's code loads, so a change applies to the next boot. See NvnDlssSceneScale().
    // The display a docked Switch 2 game is told it is connected to (settings_enums.h
    // DisplayResolution); Auto follows the monitor. Takes effect when a game starts. See
    // DockedDisplayHeight().
    SwitchableSetting<DisplayResolution> display_resolution{linkage,
                                                            DisplayResolution::Auto,
                                                            "display_resolution",
                                                            Category::Renderer,
                                                            Specialization::Default,
                                                            true,
                                                            false};
    SwitchableSetting<NvnDlssQuality> nvn_dlss_quality{linkage,
                                                       NvnDlssQuality::Native,
                                                       "nvn_dlss_quality",
                                                       Category::Renderer,
                                                       Specialization::Default,
                                                       true,
                                                       false};
    // NVN-HLE with nvn_upscaler = Dlss: DLSS gets a sub-pixel jitter on the scene's draws and the
    // camera's motion vectors (experimental). EDEN_NVN_DLSS_TEMPORAL wins over it.
    SwitchableSetting<bool> nvn_dlss_temporal{linkage,
                                              false,
                                              "nvn_dlss_temporal",
                                              Category::Renderer,
                                              Specialization::Default,
                                              true,
                                              false};
    // nvn-hle: occlusion queries run inside render passes, so a result the game asks for no
    // longer ends the pass (needs Vulkan's host query reset). Read when the NVN context starts.
    SwitchableSetting<bool> nvn_in_pass_queries{linkage,
                                                true,
                                                "nvn_in_pass_queries",
                                                Category::Renderer,
                                                Specialization::Default,
                                                true,
                                                false};
    // nvn-hle: graphics pipelines are built from VK_EXT_graphics_pipeline_library parts that are
    // compiled once and fast-linked while the whole pipeline is compiled in the background. With
    // use_asynchronous_shaders the parts and links of draws that may be skipped run on the async
    // workers (the draw waits), else on the replay thread. Read when the Vulkan device and the
    // NVN pipeline cache are created.
    SwitchableSetting<bool> nvn_pipeline_library{linkage,
                                                 false,
                                                 "nvn_pipeline_library",
                                                 Category::Renderer,
                                                 Specialization::Default,
                                                 true,
                                                 false};
    // nvn-hle: a render pass carries no external subpass dependencies (each was a full
    // ALL_COMMANDS sync before and after the pass); the replay's explicit barrier between a pass
    // and the next op stays the one sync at the boundary. Read when the NVN pipeline cache is
    // created (its render passes are made with it). See nvn/DESIGN.md "Pass boundary syncs".
    SwitchableSetting<bool> nvn_sync_diet{linkage,
                                          true,
                                          "nvn_sync_diet",
                                          Category::Renderer,
                                          Specialization::Default,
                                          true,
                                          false};
    // Mario Kart World under nvn-hle: a fixed 30 fps in-game frame rate.
    SwitchableSetting<bool> mkw_30fps{linkage, false, "mkw_30fps", Category::RendererAdvanced};

    // Graphics Settings
    ResolutionScalingInfo resolution_info{};
    SwitchableSetting<ResolutionSetup> resolution_setup{linkage, ResolutionSetup::Res1X,
                                                        "resolution_setup", Category::Renderer};

    SwitchableSetting<VSyncMode, true> vsync_mode{linkage,
                                                  VSyncMode::Mailbox,
                                                  "use_vsync",
                                                  Category::Renderer,
                                                  Specialization::RuntimeList,
                                                  true,
                                                  true};

    SwitchableSetting<ScalingFilter> scaling_filter{linkage,
                                                    ScalingFilter::Bilinear,
                                                    "scaling_filter",
                                                    Category::Renderer,
                                                    Specialization::Default,
                                                    true,
                                                    true};
    SwitchableSetting<int, true> fsr_sharpening_slider{linkage,
#ifdef __ANDROID__
                                                       0,
#else
                                                       150,
#endif
                                                       0,
                                                       200,
                                                       "fsr_sharpening_slider",
                                                       Category::Renderer,
                                                       Specialization::Scalar |
                                                           Specialization::Percentage,
                                                       true,
                                                       true};
    // What runs in place of a Switch 2 game's own DLSS upscale: AMD FSR 3.1 (the default, any
    // GPU), the game's own DLSS network (translated), NVIDIA DLSS (through NVIDIA Streamline) or
    // AMD FSR 4 (through the fsr4-vk provider). NVIDIA DLSS and FSR 4 fall back to FSR 3.1, and
    // FSR 3.1 to the game's own network, when they can't run. Takes effect when a game starts.
    // The range ends at Fsr4: the enum's later values are nvn-hle's own, never a saved choice.
    SwitchableSetting<Upscaler, true> upscaler{linkage, Upscaler::Fsr3, Upscaler::Fsr3,
                                               Upscaler::Fsr4, "upscaler", Category::Renderer};
    // The upscaler's quality mode: how big the 3D scene is drawn before it is upscaled. Native
    // (DLAA with NVIDIA DLSS) draws it at the picture's size; Performance is the game's own 720p.
    // Applies at 1X resolution with AMD FSR 3.1, NVIDIA DLSS or AMD FSR 4; other resolutions and
    // the game's own DLSS stay at Performance. Takes effect when a game starts.
    SwitchableSetting<UpscalerQuality, true> upscaler_quality{
        linkage, UpscalerQuality::Balanced, "upscaler_quality", Category::Renderer};
    // HDR10 output: the window uses an HDR10 (PQ) swapchain when Windows HDR is on, and Switch 2
    // games are told the display is HDR, so they send their own HDR picture. Takes effect when a
    // game starts.
    SwitchableSetting<bool> hdr_output{linkage, false, "hdr_output", Category::Renderer};
    // Kompas9's 3440x1440 ultrawide patch for Fortune's Weave 1.1.0 (file_sys/fefw_ultrawide.h),
    // built in; when on, the picture is also stretched to the window. Takes effect at game start.
    SwitchableSetting<bool> fefw_ultrawide{linkage, false, "fefw_ultrawide", Category::Renderer};
    // Built-in patches for Ocarina of Time (Switch 2), one game build (file_sys/oot_builtin_mods.h):
    // game speed follows the real frame time below 60 fps, and the 3D scene at full resolution
    // instead of dynamic resolution. Take effect at game start; any other game is left alone.
    SwitchableSetting<bool> oot_dynamic_fps{linkage, true, "oot_dynamic_fps", Category::Renderer};
    SwitchableSetting<bool> oot_max_resolution{linkage, true, "oot_max_resolution",
                                               Category::Renderer};
    // Built-in add-on for Donkey Kong Bananza: every frame presented at swap interval 1. The game
    // picks interval 1 or 2 by its measured frame cost, and with its double-buffered vsync a
    // frame that misses 33 ms waits until 50 ms. Off by default; any other game is left alone.
    SwitchableSetting<bool> dk_single_interval{linkage, false, "dk_single_interval",
                                               Category::Renderer};
    SwitchableSetting<AspectRatio, true> aspect_ratio{linkage,
                                                      AspectRatio::R16_9,
                                                      "aspect_ratio",
                                                      Category::Renderer,
                                                      Specialization::Default,
                                                      true,
                                                      true};

    SwitchableSetting<AntiAliasing> anti_aliasing{linkage,
                                                  AntiAliasing::None,
                                                  "anti_aliasing",
                                                  Category::Renderer,
                                                  Specialization::Default,
                                                  true,
                                                  true};

    SwitchableSetting<std::string> post_shader_chain{linkage,
                                                     std::string(),
                                                     "post_shader_chain",
                                                     Category::Renderer,
                                                     Specialization::Default,
                                                     true,
                                                     true};

    SwitchableSetting<std::string> post_shader_preset{linkage,
                                                      std::string(),
                                                      "post_shader_preset",
                                                      Category::Renderer,
                                                      Specialization::Default,
                                                      true,
                                                      true};

    SwitchableSetting<bool> post_shader_enabled{linkage,
                                                true,
                                                "post_shader_enabled",
                                                Category::Renderer,
                                                Specialization::Default,
                                                true,
                                                true};

    SwitchableSetting<bool> frame_gen{linkage, false, "frame_gen", Category::Renderer,
                                      Specialization::Default, true, false};

    // nvn-hle only: the kind of frame generation its replay is asked for (it applies none yet, see
    // nvn/nvn_features.h FrameGenTypeSupported). The emulated GPU's frame generation is always the
    // Lossless Scaling one and does not read this. Not saved: no settings row offers a choice.
    SwitchableSetting<FrameGenType> frame_gen_type{linkage,
                                                   FrameGenType::Lsfg,
                                                   "frame_gen_type",
                                                   Category::Renderer,
                                                   Specialization::Default,
                                                   false,
                                                   false};

    SwitchableSetting<u32, true> frame_gen_multiplier{linkage,
                                                      2,
                                                      2,
                                                      4,
                                                      "frame_gen_multiplier",
                                                      Category::Renderer,
                                                      Specialization::Countable,
                                                      true,
                                                      false,
                                                      &frame_gen};

    SwitchableSetting<u32, true> frame_gen_target_rate{linkage,
                                                       0,
                                                       0,
                                                       240,
                                                       "frame_gen_target_rate",
                                                       Category::Renderer,
                                                       Specialization::Countable,
                                                       true,
                                                       true,
                                                       &frame_gen};

    SwitchableSetting<bool> frame_gen_flow_scale_auto{linkage,
                                                      true,
                                                      "frame_gen_flow_scale_auto",
                                                      Category::Renderer,
                                                      Specialization::Default,
                                                      true,
                                                      false,
                                                      &frame_gen};

    SwitchableSetting<u32, true> frame_gen_flow_scale{linkage,
                                                      75,
                                                      25,
                                                      100,
                                                      "frame_gen_flow_scale",
                                                      Category::Renderer,
                                                      Specialization::Countable |
                                                          Specialization::Percentage,
                                                      true,
                                                      true,
                                                      &frame_gen};

    SwitchableSetting<u32, true> frame_gen_queue_target{linkage,
                                                        0,
                                                        0,
                                                        2,
                                                        "frame_gen_queue_target",
                                                        Category::Renderer,
                                                        Specialization::Countable,
                                                        true,
                                                        false,
                                                        &frame_gen};

    SwitchableSetting<bool> frame_gen_dump_flow{linkage, false, "frame_gen_dump_flow",
                                                Category::Renderer};

    SwitchableSetting<bool> use_asynchronous_gpu_emulation{linkage, true, "use_asynchronous_gpu_emulation",
                                                           Category::Renderer};
    // *nix platforms may have issues with the borderless windowed fullscreen mode.
    // Default to exclusive fullscreen on these platforms for now.
    SwitchableSetting<FullscreenMode, true> fullscreen_mode{linkage,
#ifdef _WIN32
                                                            FullscreenMode::Borderless,
#else
                                                            FullscreenMode::Exclusive,
#endif
                                                            "fullscreen_mode",
                                                            Category::Renderer,
                                                            Specialization::Default,
                                                            true,
                                                            true};

    SwitchableSetting<u8, false> bg_red{
                                        linkage, 0, "bg_red", Category::Renderer, Specialization::Default, true, true};
    SwitchableSetting<u8, false> bg_green{
                                          linkage, 0, "bg_green", Category::Renderer, Specialization::Default, true, true};
    SwitchableSetting<u8, false> bg_blue{
                                         linkage, 0, "bg_blue", Category::Renderer, Specialization::Default, true, true};

    SwitchableSetting<GpuAccuracy, true> gpu_accuracy{linkage,
                                                      GpuAccuracy::Low,
                                                      "gpu_accuracy",
                                                      Category::RendererAdvanced,
                                                      Specialization::Default,
                                                      true,
                                                      true};

    GpuAccuracy current_gpu_accuracy{GpuAccuracy::High};

    SwitchableSetting<DmaAccuracy, true> dma_accuracy{linkage,
                                                      DmaAccuracy::Default,
                                                      "dma_accuracy",
                                                      Category::RendererAdvanced,
                                                      Specialization::Default,
                                                      true,
                                                      true};

    SwitchableSetting<GpuFenceBehavior, true> gpu_fence_behavior{linkage,
                                                                 GpuFenceBehavior::Default,
                                                                 GpuFenceBehavior::Default,
                                                                 GpuFenceBehavior::Accurate,
                                                                 "gpu_fence_behavior",
                                                                 Category::RendererAdvanced,
                                                                 Specialization::Default,
                                                                 true,
                                                                 true};

    SwitchableSetting<VramUsageMode, true> vram_usage_mode{linkage,
                                                           VramUsageMode::Conservative,
                                                           "vram_usage_mode",
                                                           Category::RendererAdvanced};

    SwitchableSetting<NvdecEmulation> nvdec_emulation{linkage, NvdecEmulation::Cpu,
                                                      "nvdec_emulation", Category::RendererAdvanced};

    SwitchableSetting<AnisotropyMode, true> max_anisotropy{linkage,
#ifdef __ANDROID__
                                                           AnisotropyMode::Default,
#else
                                                           AnisotropyMode::X16,
#endif
                                                           "max_anisotropy",
                                                           Category::RendererAdvanced};
    SwitchableSetting<AstcDecodeMode, true> accelerate_astc{linkage,
                                                            AstcDecodeMode::Gpu,
                                                            "accelerate_astc",
                                                            Category::RendererAdvanced};

    SwitchableSetting<FramePacingMode, true> frame_pacing_mode{linkage,
                                                               FramePacingMode::Target_Auto,
                                                               FramePacingMode::Target_Auto,
                                                               FramePacingMode::Target_120,
                                                               "frame_pacing_mode",
                                                               Category::RendererAdvanced,
                                                               Specialization::Default,
                                                               true,
                                                               true};

    // Smart (the default) and Auto: see ResolveAstcRecompression.
    SwitchableSetting<AstcRecompression, true> astc_recompression{linkage,
                                                                  AstcRecompression::Smart,
                                                                  "astc_recompression",
                                                                  Category::RendererAdvanced};
    // nvn-hle only: with the BC3 stand-in kind, hold each ASTC texture in the BC format its
    // channels need (BC4 luminance, BC5 luminance+alpha, BC1 opaque colour, BC3 the rest) instead
    // of BC3 everywhere. EDEN_NX2_NVN_SMART_BC overrides it; the parts have their own env switches.
    SwitchableSetting<bool> nvn_smart_bc{linkage, true, "nvn_smart_bc",
                                         Category::RendererAdvanced};


    SwitchableSetting<bool> sync_memory_operations{linkage,
                                                   false,
                                                   "sync_memory_operations",
                                                   Category::RendererAdvanced,
                                                   Specialization::Default,
                                                   true,
                                                   true};

    SwitchableSetting<bool> renderer_force_max_clock{linkage, false, "force_max_clock",
                                                     Category::RendererAdvanced};

    SwitchableSetting<bool> use_disk_shader_cache{linkage, true, "use_disk_shader_cache",
                                                  Category::RendererAdvanced};

    // A pipeline cache entry written by an older shader translator is translated again while
    // the game loads instead of being skipped (and compiled again in the middle of play).
    SwitchableSetting<bool> rebuild_stale_pipeline_cache{
        linkage, true, "rebuild_stale_pipeline_cache", Category::RendererAdvanced};

    // nvn-hle: precompile the game's shader package before the first frame (currently Kirby Air
    // Riders only). Takes several minutes on the first boot, recommended for smooth gameplay.
    SwitchableSetting<bool> nvn_precompile_pipelines{
        linkage, true, "nvn_precompile_pipelines", Category::RendererAdvanced};

    SwitchableSetting<bool> use_vulkan_driver_pipeline_cache{
        linkage, true, "use_vulkan_driver_pipeline_cache", Category::RendererAdvanced,
        Specialization::Default};

    SwitchableSetting<bool> enable_compute_pipelines{linkage, false, "enable_compute_pipelines",
                                                     Category::RendererAdvanced};

    SwitchableSetting<bool> use_video_framerate{linkage, false, "use_video_framerate",
                                                Category::RendererAdvanced};

    // On by default on desktop: Ocarina of Time's auto-exposure reads a GPU-written light-sum
    // block on the CPU, and without the write-back the outdoor scenes lock about 8x too bright.
    SwitchableSetting<bool> use_reactive_flushing{linkage,
#ifdef __ANDROID__
                                                  false,
#else
                                                  true,
#endif
                                                  "use_reactive_flushing",
                                                  Category::RendererAdvanced};

    SwitchableSetting<bool> barrier_feedback_loops{linkage, true, "barrier_feedback_loops",
                                                   Category::RendererAdvanced};

    SwitchableSetting<bool> enable_buffer_history{linkage,
                                                  false,
                                                  "enable_buffer_history",
                                                  Category::RendererAdvanced,
                                                  Specialization::Default,
                                                  true,
                                                  true};

#ifdef __ANDROID__
    SwitchableSetting<bool> use_optimized_vertex_buffers{linkage,
                                                 false,
                                                 "use_optimized_vertex_buffers",
                                                 Category::RendererAdvanced,
                                                 Specialization::Default,
                                                 true,
                                                 true};
#endif

    // Renderer Hacks //
    SwitchableSetting<GpuClock> gpu_clock{linkage,
                                          GpuClock::Boost,
                                          "fast_gpu_time",
                                          Category::System,
                                          Specialization::Default,
                                          true,
                                          true};

    SwitchableSetting<bool> skip_cpu_inner_invalidation{linkage,
                                                        false,
                                                        "skip_cpu_inner_invalidation",
                                                        Category::RendererHacks,
                                                        Specialization::Default,
                                                        true,
                                                        true};
    SwitchableSetting<bool> async_presentation{linkage,
#ifdef __ANDROID__
                                               true,
#else
                                               false,
#endif
                                               "async_presentation", Category::RendererHacks};

    SwitchableSetting<bool> fix_bloom_effects{linkage, false, "fix_bloom_effects",
                                                     Category::RendererHacks};

    SwitchableSetting<bool> emulate_bgr565{linkage, false, "emulate_bgr565",
                                            Category::RendererHacks};

    SwitchableSetting<bool> use_asynchronous_shaders{linkage, true, "use_asynchronous_shaders",
                                                     Category::RendererHacks};

    SwitchableSetting<GpuUnswizzleSize> gpu_unswizzle_texture_size{linkage,
                                                  GpuUnswizzleSize::Large,
                                                  "gpu_unswizzle_texture_size",
                                                  Category::RendererHacks,
                                                  Specialization::Default};

    SwitchableSetting<GpuUnswizzle> gpu_unswizzle_stream_size{linkage,
                                                  GpuUnswizzle::Medium,
                                                  "gpu_unswizzle_stream_size",
                                                  Category::RendererHacks,
                                                  Specialization::Default};

    SwitchableSetting<GpuUnswizzleChunk> gpu_unswizzle_chunk_size{linkage,
                                                  GpuUnswizzleChunk::Medium,
                                                  "gpu_unswizzle_chunk_size",
                                                  Category::RendererHacks,
                                                  Specialization::Default};

    SwitchableSetting<bool> gpu_unswizzle_enabled{linkage, false, "gpu_unswizzle_enabled",
                                                  Category::RendererHacks};

    SwitchableSetting<ExtendedDynamicState> dyna_state{linkage,
#if defined(__ANDROID__)
                                           ExtendedDynamicState::Disabled,
#elif defined(__APPLE__)
                                           ExtendedDynamicState::Disabled,
#else
                                           ExtendedDynamicState::EDS2,
#endif
                                           "dyna_state",
                                           Category::RendererExtensions};

    SwitchableSetting<u32, true> sample_shading{linkage,
                                                0,
                                                0,
                                                100,
                                                "sample_shading_fraction",
                                                Category::RendererExtensions,
                                                Specialization::Scalar};

    SwitchableSetting<bool> vertex_input_dynamic_state{linkage,
#ifdef __ANDROID__
                                                       false,
#else
                                                       true,
#endif
                                                       "vertex_input_dynamic_state", Category::RendererExtensions};

    Setting<bool> renderer_debug{linkage, false, "debug", Category::RendererDebug};
    Setting<bool> renderer_shader_feedback{linkage, false, "shader_feedback",
                                           Category::RendererDebug};
    Setting<bool> enable_nsight_aftermath{linkage, false, "nsight_aftermath",
                                          Category::RendererDebug};
    Setting<bool> disable_shader_loop_safety_checks{
                                                    linkage, false, "disable_shader_loop_safety_checks", Category::RendererDebug};
    Setting<bool> enable_renderdoc_hotkey{linkage, false, "renderdoc_hotkey",
                                          Category::RendererDebug};
#if defined(__ANDROID__) && defined(ARCHITECTURE_arm64)
    // Debug override for automatic BCn patching detection
    Setting<bool> patch_old_qcom_drivers{linkage, false, "patch_old_qcom_drivers",
                                         Category::RendererDebug};
#endif
    SwitchableSetting<bool> disable_buffer_reorder{linkage, false, "disable_buffer_reorder",
                                         Category::RendererDebug,
                                         Specialization::Default,
                                                         true,
                                                         true};

    // System
    SwitchableSetting<Language, true> language_index{linkage,
                                                     Language::EnglishAmerican,
                                                     "language_index",
                                                     Category::System};
    SwitchableSetting<Region, true> region_index{linkage, Region::Usa, "region_index", Category::System};
    SwitchableSetting<TimeZone, true> time_zone_index{linkage, TimeZone::Auto, "time_zone_index", Category::System};
    Setting<u32> serial_battery{linkage, 0, "serial_battery", Category::Debugging};
    Setting<u32> serial_unit{linkage, 0, "serial_unit", Category::Debugging};
    // Measured in seconds since epoch
    SwitchableSetting<bool> custom_rtc_enabled{linkage, false, "custom_rtc_enabled", Category::System, Specialization::Paired, true, true};
    SwitchableSetting<s64> custom_rtc{
                                      linkage, 0,    "custom_rtc",       Category::System, Specialization::Time,
                                      false,   true, &custom_rtc_enabled};
    SwitchableSetting<s64, true> custom_rtc_offset{linkage,
                                                   0,
                                                   (std::numeric_limits<s64>::min)(),
                                                   (std::numeric_limits<s64>::max)(),
                                                   "custom_rtc_offset",
                                                   Category::System,
                                                   Specialization::Countable,
                                                   true,
                                                   true};
    SwitchableSetting<bool> rng_seed_enabled{
                                             linkage, false, "rng_seed_enabled", Category::System, Specialization::Paired, true, true};
    SwitchableSetting<u32> rng_seed{
                                    linkage, 0,    "rng_seed",       Category::System, Specialization::Hex,
                                    true,    true, &rng_seed_enabled};
    Setting<std::string> device_name{
        linkage, "n2den", "device_name", Category::System, Specialization::Default, true, true};

    Setting<s32> current_user{linkage, 0, "current_user", Category::System};

    SwitchableSetting<ConsoleMode> use_docked_mode{linkage,
#ifdef __ANDROID__
                                                   ConsoleMode::Handheld,
#else
                                                   ConsoleMode::Docked,
#endif
                                                   "use_docked_mode",
                                                   Category::System,
                                                   Specialization::Radio,
                                                   true,
                                                   true};

    // Controls
    InputSetting<std::array<PlayerInput, 10>> players;
    Setting<bool> disable_wgi_xinput{
        linkage, false, "disable_wgi_xinput", Category::Controls, Specialization::Default,
// Only read/write disable_wgi_xinput on Windows platforms
#ifdef _WIN32
        true
#else
        false
#endif
    };
    Setting<bool> enable_raw_input{
        linkage, false, "enable_raw_input", Category::Controls, Specialization::Default,
// Only read/write enable_raw_input on Windows platforms
#ifdef _WIN32
        true
#else
        false
#endif
    };
    Setting<bool> controller_navigation{linkage, true, "controller_navigation", Category::Controls};
    Setting<bool> enable_joycon_driver{linkage, true, "enable_joycon_driver", Category::Controls};
    Setting<bool> enable_procon_driver{linkage, false, "enable_procon_driver", Category::Controls};

    SwitchableSetting<bool> vibration_enabled{linkage, true, "vibration_enabled",
                                              Category::Controls};
    SwitchableSetting<bool> enable_accurate_vibrations{linkage, false, "enable_accurate_vibrations",
                                                       Category::Controls};

    SwitchableSetting<bool> motion_enabled{linkage, true, "motion_enabled", Category::Controls};
    Setting<std::string> udp_input_servers{linkage, "127.0.0.1:26760", "udp_input_servers",
                                           Category::Controls};
    Setting<bool> enable_udp_controller{linkage, false, "enable_udp_controller",
                                        Category::Controls};

    Setting<bool> pause_tas_on_load{linkage, true, "pause_tas_on_load", Category::Controls};
    Setting<bool> tas_enable{linkage, false, "tas_enable", Category::Controls};
    Setting<bool> tas_loop{linkage, false, "tas_loop", Category::Controls};
    Setting<bool> tas_show_recording_dialog{linkage, true, "tas_show_recording_dialog", Category::Controls};

    Setting<bool> mouse_panning{
                                linkage, false, "mouse_panning", Category::Controls, Specialization::Default, false};
    Setting<u8, true> mouse_panning_sensitivity{
                                                linkage, 50, 1, 100, "mouse_panning_sensitivity", Category::Controls};
    Setting<bool> mouse_enabled{linkage, false, "mouse_enabled", Category::Controls};

    Setting<u8, true> mouse_panning_x_sensitivity{
                                                  linkage, 50, 1, 100, "mouse_panning_x_sensitivity", Category::Controls};
    Setting<u8, true> mouse_panning_y_sensitivity{
                                                  linkage, 50, 1, 100, "mouse_panning_y_sensitivity", Category::Controls};
    Setting<u8, true> mouse_panning_deadzone_counterweight{
                                                           linkage, 20, 0, 100, "mouse_panning_deadzone_counterweight", Category::Controls};
    Setting<u8, true> mouse_panning_decay_strength{
                                                   linkage, 18, 0, 100, "mouse_panning_decay_strength", Category::Controls};
    Setting<u8, true> mouse_panning_min_decay{
                                              linkage, 6, 0, 100, "mouse_panning_min_decay", Category::Controls};

    Setting<bool> emulate_analog_keyboard{linkage, false, "emulate_analog_keyboard",
                                          Category::Controls};
    Setting<bool> keyboard_enabled{linkage, false, "keyboard_enabled", Category::Controls};

    Setting<bool> debug_pad_enabled{linkage, false, "debug_pad_enabled", Category::Controls};
    ButtonsRaw debug_pad_buttons;
    AnalogsRaw debug_pad_analogs;

    TouchscreenInput touchscreen;

    Setting<std::string> touch_device{linkage, "min_x:100,min_y:50,max_x:1800,max_y:850",
                                      "touch_device", Category::Controls};
    Setting<u32> touch_from_button_map_index{linkage, 0, "touch_from_button_map",
                                             Category::Controls};
    std::vector<TouchFromButtonMap> touch_from_button_maps;

    Setting<bool> enable_ring_controller{linkage, true, "enable_ring_controller",
                                         Category::Controls};
    RingconRaw ringcon_analogs;

    Setting<bool> enable_ir_sensor{linkage, false, "enable_ir_sensor", Category::Controls};
    Setting<std::string> ir_sensor_device{linkage, "auto", "ir_sensor_device", Category::Controls};

    Setting<bool> random_amiibo_id{linkage, false, "random_amiibo_id", Category::Controls};

    // Data Storage
    Setting<bool> use_virtual_sd{linkage, true, "use_virtual_sd", Category::DataStorage};

    // Debugging
    bool record_frame_times;
    Setting<bool> use_gdbstub{linkage, false, "use_gdbstub", Category::Debugging};
    Setting<u16> gdbstub_port{linkage, 6543, "gdbstub_port", Category::Debugging};
    SwitchableSetting<std::string> program_args{linkage,
                                                std::string(),
                                                "program_args",
                                                Category::Debugging,
                                                Specialization::Default,
                                                true,    // save_ - persist in config file
                                                false};  // runtime_modifiable_ - startup-only
    Setting<bool> dump_exefs{linkage, false, "dump_exefs", Category::Debugging};
    Setting<bool> dump_nso{linkage, false, "dump_nso", Category::Debugging};
    Setting<bool> dump_guest_shaders{
                               linkage, false, "dump_guest_shaders", Category::DebuggingGraphics, Specialization::Default,
                               false};
    Setting<bool> dump_macros{
                              linkage, false, "dump_macros", Category::DebuggingGraphics, Specialization::Default, false};
    Setting<bool> enable_fs_access_log{linkage, false, "enable_fs_access_log", Category::Debugging};
    Setting<bool> reporting_services{
                                     linkage, false, "reporting_services", Category::Debugging, Specialization::Default, false};
    Setting<bool> quest_flag{linkage, false, "quest_flag", Category::Debugging};
    Setting<bool> disable_macro_jit{linkage, false, "disable_macro_jit",
                                    Category::DebuggingGraphics};
    Setting<bool> disable_macro_hle{linkage, false, "disable_macro_hle",
                                    Category::DebuggingGraphics};
    Setting<bool> extended_logging{
                                   linkage, false, "extended_logging", Category::Debugging, Specialization::Default, false};
    Setting<bool> use_debug_asserts{linkage, false, "use_debug_asserts", Category::Debugging};
    Setting<bool> use_auto_stub{
                                linkage, false, "use_auto_stub", Category::Debugging};
    Setting<bool> enable_all_controllers{linkage, false, "enable_all_controllers",
                                         Category::Debugging};
    Setting<bool> perform_vulkan_check{linkage, true, "perform_vulkan_check", Category::Debugging};
    Setting<bool> disable_web_applet{linkage, true, "disable_web_applet", Category::Debugging};

    // GPU Logging
    Setting<GpuLogLevel> gpu_log_level{linkage, GpuLogLevel::Off, "gpu_log_level",
                                       Category::Debugging};
    Setting<bool> gpu_log_vulkan_calls{linkage, true, "gpu_log_vulkan_calls", Category::Debugging};
    Setting<bool> gpu_log_shader_dumps{linkage, false, "gpu_log_shader_dumps", Category::Debugging};
    Setting<bool> gpu_log_memory_tracking{linkage, true, "gpu_log_memory_tracking",
                                           Category::Debugging};
    Setting<bool> gpu_log_driver_debug{linkage, true, "gpu_log_driver_debug", Category::Debugging};
    Setting<s32> gpu_log_ring_buffer_size{linkage, 512, "gpu_log_ring_buffer_size",
                                           Category::Debugging};

    SwitchableSetting<u16, true> debug_knobs{linkage,
                                           0,
                                           0,
                                           65535,
                                           "debug_knobs",
                                           Category::Debugging,
                                           Specialization::Countable,
                                           true,
                                           true};

    // Miscellaneous
    Setting<std::string> log_filter{linkage, "*:Info", "log_filter", Category::Miscellaneous};
    Setting<bool> log_flush_line{linkage, false, "flush_line", Category::Miscellaneous, Specialization::Default, true, true};
    Setting<bool> censor_username{linkage, true, "censor_username", Category::Miscellaneous};
    Setting<bool> first_launch{linkage, true, "first_launch", Category::Miscellaneous};

    // Network
    Setting<std::string> network_interface{linkage, std::string(), "network_interface",
                                           Category::Network};
    SwitchableSetting<bool> airplane_mode{linkage, true, "airplane_mode", Category::Network};

    // WebService
    Setting<std::string> web_api_url{linkage, "api.ynet-fun.xyz", "web_api_url",
                                     Category::WebService};
    Setting<std::string> eden_username{linkage, "n2den", "eden_username",
                                       Category::WebService};
    Setting<std::string> eden_token{linkage, "",
                                    "eden_token", Category::WebService};

    // Add-Ons
    std::map<u64, std::vector<std::string>> disabled_addons;

    // Per-game overrides
    bool use_squashed_iterated_blend;
    // Set when the built-in ultrawide patch was actually applied to the running game (the
    // fefw_ultrawide setting alone does not mean it was: it fits only one game build).
    bool fefw_ultrawide_active = false;

};

extern Values values;

constexpr u32 MIN_FRAME_GEN_MULTIPLIER = 2;
constexpr u32 MAX_FRAME_GEN_MULTIPLIER = 4;

[[nodiscard]] u32 FrameGenMultiplier();

[[nodiscard]] size_t FrameGenGenerations();

[[nodiscard]] size_t FrameGenMaxGenerations();

bool GetDebugKnobAt(u8 i);

void UpdateGPUAccuracy();
bool IsGPULevelHigh();

// Whether the program being loaded is a Switch 2 one (set by the core before the GPU starts).
void SetCurrentProgramIsSwitch2(bool is_switch2);
bool CurrentProgramIsSwitch2();

// Whether the docked display reports 3840x2160 to the program: on for Switch 2 programs (the
// console docks to a 4K TV), off for Switch 1 programs, which size their framebuffers from the
// default display resolution. EDEN_NX2_DOCKED_DEFAULT_4K=0/1 forces it for any program.
[[nodiscard]] bool DockedDisplayIs4K();
// The docked display's height a program sees: 1080 for Switch 1 programs; for Switch 2 programs
// the display_resolution setting (Auto: the largest of 1080, 1440 and 2160 that the host display
// holds, 2160 while it is unknown). EDEN_NX2_DOCKED_DEFAULT_4K=1 forces 2160, =0 1080. The width
// is 16:9 of it.
[[nodiscard]] u32 DockedDisplayHeight();
// The host display's size in pixels, for display_resolution Auto (the frontend sets it when a
// game starts); 0 when unknown.
void SetHostDisplaySize(u32 width, u32 height);

// Why nvn-hle (the NVN high-level emulation) is on or off for the program being started.
enum class NvnHleReason {
    EnvironmentOn,   // EDEN_NVN_HLE set to anything but "0": on for any program
    EnvironmentOff,  // EDEN_NVN_HLE=0
    SettingHle,      // graphics_path = nvn-hle and the program is a Switch 2 one
    SettingEmulated, // graphics_path = Emulated GPU
    NotSwitch2,      // graphics_path = nvn-hle, but it only exists for the Switch 2 NVN SDK
};
struct NvnHleChoice {
    bool hle{};
    NvnHleReason reason{NvnHleReason::SettingEmulated};
};
// Pure form (tests): `environment` is the value of EDEN_NVN_HLE (nullptr when unset).
[[nodiscard]] NvnHleChoice ChooseNvnHle(const char* environment, GraphicsPath setting,
                                        bool switch2_program);
// The choice for the program being started: EDEN_NVN_HLE (1/0) overrides the graphics_path setting;
// Switch 1 programs always use the emulated GPU unless the variable forces nvn-hle. Valid once
// SetCurrentProgramIsSwitch2 was called for the program (the core does it before the GPU is
// created) and until it ends.
[[nodiscard]] NvnHleChoice ResolveNvnHle();
[[nodiscard]] const char* NvnHleReasonText(NvnHleReason reason);

// NVN-HLE upscaling and renderer choices (nvn_upscaler, nvn_dlss_temporal, nvn_renderer). Each
// EDEN_NVN_* variable that is set (non-empty) wins over its setting, so scripted runs keep their
// meaning; the variables are read once per process, the settings on every call. With the variables
// unset and the settings at their defaults every answer is the long-standing one (off, Vulkan).
// The sink evaluates DLSS/DLAA itself: EDEN_NVN_DLSS ("1" on, anything else off), else
// nvn_upscaler == Dlss or Console native (Auto, for the game's own DLSS calls).
[[nodiscard]] bool NvnSinkDlss();
// The sink evaluates AMD FSR 3.1 where it would evaluate DLSS (replaced networks and the game's
// own DLSS calls): EDEN_NVN_FSR3 ("1" on, anything else off), else nvn_upscaler == Fsr3. It wins
// over NvnSinkDlss() when both are on.
[[nodiscard]] bool NvnSinkFsr3();
// A temporal upscaler (DLSS or FSR 3.1) writes the output: NvnSinkDlss() || NvnSinkFsr3().
[[nodiscard]] bool NvnSinkTemporalUpscaler();
// NVN-HLE upscaler "Console native" (nvn_upscaler == Auto): the game's own upscaling runs as on
// the console: its networks (NDSR) as it ships them, its DLSS calls on real DLSS.
[[nodiscard]] bool NvnConsoleNative();
// A game's upscaling network that keeps the picture's size is replaced too:
// EDEN_NVN_REPLACE_SAME_SIZE_NETWORK ("1" on, anything else off), else nvn_upscaler != Auto.
[[nodiscard]] bool NvnReplaceSameSizeNetwork();
// DLSS temporal inputs (jitter, camera motion vectors) are asked for: EDEN_NVN_DLSS_TEMPORAL ("1"
// on, anything else off), else nvn_dlss_temporal while nvn_upscaler == Dlss, and always with
// NvnSinkFsr3() and with NvnFrameGenFsr3(). They also need NvnSinkTemporalUpscaler().
[[nodiscard]] bool NvnDlssTemporalRequested();
// The sink generates frames with AMD FSR 3.1 frame interpolation (nvn_fsr3_fi.h). A developer
// switch, not an option for users yet: only EDEN_NVN_FRAME_GEN ("1" on, anything else off) turns
// it on; the frame_gen setting does not. It needs the scene's depth and motion, so it also needs
// NvnSinkTemporalUpscaler().
[[nodiscard]] bool NvnFrameGenFsr3();
// A replaced network that enlarges the picture is written by a plain bilinear blit instead of
// FSR 1: nvn_upscaler == Copy (no variable of its own; EDEN_NVN_DLSS=1 still makes DLSS write it).
[[nodiscard]] bool NvnBilinearUpscale();
// The DLSS quality level whose scene share a supported game's code is patched to draw at:
// nvn_dlss_quality while NVN-HLE runs the game (ResolveNvnHle) and the sink's DLSS is on
// (NvnSinkDlss), else Native (the game unchanged). Asked when the game's code loads.
[[nodiscard]] NvnDlssQuality NvnDlssSceneQuality();
// NVN-HLE's renderer: EDEN_NVN_RENDERER ("d3d12" is Direct3D 12, anything else Vulkan), else
// nvn_renderer. Callers ask only when NVN-HLE is on and Direct3D 12 is built in.
[[nodiscard]] NvnRenderer NvnRendererChoice();

// The Frame Rate Cap: 0 for Auto, else the capped rate in Hz.
u32 FrameRateCap();

bool IsDMALevelDefault();
bool IsDMALevelSafe();

bool IsGPUFenceBehaviorDefault();
bool IsGPUFenceBehaviorBalanced();
bool IsGPUFenceBehaviorAccurate();

bool IsFastmemEnabled();
void SetNceEnabled(bool is_64bit);
bool IsNceEnabled();

void SetCurrentProgramID(u64 program_id);
u64 GetCurrentProgramID();

/// The swap interval to present at instead of the game's: 1 for Donkey Kong Bananza with
/// dk_single_interval on (or N from EDEN_NX2_SWAP_INTERVAL, any game), else 0 (the game's).
u32 ForcedSwapInterval();

bool IsOpenGL();

bool IsDockedMode();

float Volume();

// speed limit ops
u16 SpeedLimit();
void SetSpeedMode(const SpeedMode &mode);
void ToggleStandardMode();
void ToggleTurboMode();
void ToggleSlowMode();

std::string GetTimeZoneString(TimeZone time_zone);

void LogSettings();

void TranslateResolutionInfo(ResolutionSetup setup, ResolutionScalingInfo& info);
void UpdateRescalingInfo();

/// Decides what ASTC textures become for this boot of the renderer: astc_recompression. Smart (the
/// default) needs the GPU re-compression (gpu_bcn_transcode): each texture then takes the BC format
/// its channels need (BC1, BC3, BC4 or BC5, chosen per image by the Vulkan texture cache); where the
/// GPU does not re-compress, Smart decides as Auto does. Auto is BC3 when the renderer re-compresses
/// ASTC on the GPU. Otherwise (the
/// CPU would re-compress them) uncompressed where the emulator may use about 15 GB of video memory
/// (memory_limit_bytes, 0 when unknown, which picks BC3) below 1.5x resolution (and at 1x with the
/// ultrawide patch), BC3 otherwise. Logs the choice.
void ResolveAstcRecompression(u64 memory_limit_bytes, bool gpu_bcn_transcode = false);

/// Whether ASTC may be re-compressed to BC1/BC3 on the GPU (Vulkan, ASTC decoding on the GPU).
/// EDEN_GPU_BCN_TRANSCODE=0 turns it off, for comparisons.
bool GpuBcnTranscodeAllowed();

/// Whether the window's swapchain is HDR10 (set by the Vulkan swapchain when hdr_output is on and
/// the display accepts HDR10). Games are only told the display is HDR while this is true.
bool HdrOutputActive();
void SetHdrOutputActive(bool active);

/// The upscaler that last replaced or ran a game's DLSS upscale (a static string such as
/// "AMD FSR 3.1"), or nullptr before any has run this boot. Shown in the status bar.
const char* ActiveUpscaler();
void SetActiveUpscaler(const char* name);

/// What ASTC textures become (never Auto): the choice ResolveAstcRecompression made at the
/// renderer's start, so it can't change under images already made. Smart means BC3 to every caller
/// that sees only the pixel format (sizes, the CPU path, view formats); images the GPU re-compresses
/// may hold a smaller BC format (Vulkan Image::SmartFormat).
AstcRecompression EffectiveAstcRecompression();
/// nvn-hle decodes ASTC itself and needs uncompressed host formats for its stand-ins: it sets this
/// for the boot (the saved setting stays untouched); std::nullopt clears it. Wins over the resolved
/// mode in EffectiveAstcRecompression.
void SetAstcRecompressionOverride(std::optional<AstcRecompression> value);

// Restore the global state of all applicable settings in the Values struct
void RestoreGlobalState(bool is_powered_on);

bool IsConfiguringGlobal();
void SetConfiguringGlobal(bool is_global);

} // namespace Settings
