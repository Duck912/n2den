// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2024 Torzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shared_translation.h"

#include <map>
#include <memory>
#include <utility>
#include <QCoreApplication>
#include "common/settings.h"
#include "common/settings_enums.h"
#include "common/settings_setting.h"
#include "common/time_zone.h"
#include "qt_common/config/uisettings.h"

namespace ConfigurationShared {

std::unique_ptr<TranslationMap> InitializeTranslations(QObject* parent) {
    std::unique_ptr<TranslationMap> translations = std::make_unique<TranslationMap>();
    const auto& tr = [](const char* text) -> QString { return QCoreApplication::translate("ConfigurationShared", text); };

#define INSERT(SETTINGS, ID, NAME, TOOLTIP)                                                        \
    translations->insert(std::pair{SETTINGS::values.ID.Id(), std::pair{(NAME), (TOOLTIP)}})

    // A setting can be ignored by giving it a blank name

    // Applets
    INSERT(Settings, cabinet_applet_mode, tr("Amiibo editor"), QString());
    INSERT(Settings, controller_applet_mode, tr("Controller configuration"), QString());
    INSERT(Settings, data_erase_applet_mode, tr("Data erase"), QString());
    INSERT(Settings, error_applet_mode, tr("Error"), QString());
    INSERT(Settings, net_connect_applet_mode, tr("Net connect"), QString());
    INSERT(Settings, player_select_applet_mode, tr("Player select"), QString());
    INSERT(Settings, swkbd_applet_mode, tr("Software keyboard"), QString());
    INSERT(Settings, mii_edit_applet_mode, tr("Mii Edit"), QString());
    INSERT(Settings, web_applet_mode, tr("Online web"), QString());
    INSERT(Settings, shop_applet_mode, tr("Shop"), QString());
    INSERT(Settings, photo_viewer_applet_mode, tr("Photo viewer"), QString());
    INSERT(Settings, offline_web_applet_mode, tr("Offline web"), QString());
    INSERT(Settings, login_share_applet_mode, tr("Login share"), QString());
    INSERT(Settings, wifi_web_auth_applet_mode, tr("Wifi web auth"), QString());
    INSERT(Settings, my_page_applet_mode, tr("My page"), QString());
    INSERT(Settings, enable_overlay, tr("Enable Overlay Applet"),
           tr("Enables Horizon\'s built-in overlay applet. Press and hold the home button for 1 "
              "second to show it."));

    // Audio
    INSERT(Settings, sink_id, tr("Output Engine:"), QString());
    INSERT(Settings, audio_output_device_id, tr("Output Device:"), QString());
    INSERT(Settings, audio_input_device_id, tr("Input Device:"), QString());
    INSERT(Settings, audio_muted, tr("Mute audio"), QString());
    INSERT(Settings, volume, tr("Volume:"), QString());
    INSERT(Settings, dump_audio_commands, QString(), QString());
    INSERT(UISettings, mute_when_in_background, tr("Mute audio when in background"), QString());

    // Core
    INSERT(Settings, use_multi_core, tr("Multicore CPU Emulation"),
           tr("This option increases CPU emulation thread use from 1 to the maximum of 4.\n"
              "This is mainly a debug option and shouldn't be disabled."));
    INSERT(Settings, memory_layout_mode, tr("Memory Layout"),
           tr("Increases the amount of emulated RAM.\nDoesn't affect performance/stability but may "
              "allow HD texture "
              "mods to load."));
    INSERT(Settings, use_speed_limit, QString(), QString());
    INSERT(Settings, current_speed_mode, QString(), QString());
    INSERT(Settings, speed_limit, tr("Limit Speed Percent"),
           tr("Controls the game's maximum rendering speed, but it's up to each game if it runs "
              "faster or not.\n200% for a 30 FPS game is 60 FPS, and for a "
              "60 FPS game it will be 120 FPS.\nDisabling it means unlocking the framerate to the "
              "maximum your PC can reach."));

    INSERT(Settings, turbo_speed_limit, tr("Turbo Speed"),
           tr("When the Turbo Speed hotkey is pressed, the speed will be limited to this "
              "percentage."));
    INSERT(Settings, slow_speed_limit, tr("Slow Speed"),
           tr("When the Slow Speed hotkey is pressed, the speed will be limited to this "
              "percentage."));

    INSERT(Settings, sync_core_speed, tr("Synchronize Core Speed"),
           tr("Synchronizes CPU core speed with the game's maximum rendering speed to boost FPS "
              "without affecting game speed (animations, physics, etc.).\n"
              "Can help reduce stuttering at lower framerates."));

    // Cpu
    INSERT(Settings, cpu_accuracy, tr("Accuracy:"),
           tr("Change the accuracy of the emulated CPU (for debugging only)."));
    INSERT(Settings, cpu_backend, tr("Backend:"), QString());
    INSERT(Settings, cpu_jit_cache, tr("JIT disk cache:"),
           tr("Keeps Dynarmic NX2's translated CPU code on disk, so later launches of a game skip most of "
              "the compiling.\nTranslations: saves the translated blocks.\nTranslations + x64 code: "
              "also saves the generated x64 code, so later launches skip code generation too (larger cache file).\n"
              "With the cache on, each game is loaded at the same address on every launch.\n\n"
              "The status bar shows the CPU mode: NX2 (no disk cache), NX2·C (translations), "
              "NX2·x64 (translations + x64 code), or NCE. While a game runs, the percentage is the "
              "share of compiled blocks that came from the cache."));
    INSERT(Settings, cpu_jit_precompile, tr("Precompile CPU code:"),
           tr("Builds a game's CPU code into the JIT disk cache while the game loads, so play does not "
              "stutter to compile it.\nOff: CPU code is compiled as the game reaches it, which causes "
              "stutter the first time.\nPreviously played areas: at launch, rebuilds the code from earlier "
              "sessions when needed (for example after an emulator update). Quick, but new areas still "
              "stutter once.\nEntire game: at first launch, builds all of the game's code. Takes longer "
              "once and uses more disk space; removes CPU compile stutter. Games without a code list get "
              "previously played areas.\n\n"
              "Needs the JIT disk cache set to Translations + x64 code (the other modes do not keep the "
              "built code), so it is greyed out otherwise."));

    // CPU Clocks is hidden: it ran Fortune's Weave's clock fast (see CoreTiming::GetClockTicks).
    INSERT(Settings, cpu_clock, QString(), QString());

    INSERT(Settings, use_custom_cpu_ticks, QString(), QString());
    INSERT(Settings, cpu_ticks, tr("Custom CPU Ticks"),
           tr("Set a custom value of CPU ticks. Higher values can increase performance, but may "
              "cause deadlocks. A range of 77-21000 is recommended."));
    INSERT(Settings, cpu_backend, tr("Backend:"), QString());

    // Cpu Debug

    // Cpu Unsafe
    INSERT(
        Settings, cpuopt_unsafe_host_mmu, tr("Enable Host MMU Emulation (fastmem)"),
        tr("This optimization speeds up memory accesses by the guest program.\nEnabling it causes "
           "guest memory reads/writes to be done directly into memory and make use of Host's "
           "MMU.\nDisabling this forces all memory accesses to use Software MMU Emulation."));
    INSERT(
        Settings, cpuopt_unsafe_unfuse_fma,
        tr("Unfuse FMA (improve performance on CPUs without FMA)"),
        tr("This option improves speed by reducing accuracy of fused-multiply-add instructions on "
           "CPUs without native FMA support."));
    INSERT(
        Settings, cpuopt_unsafe_reduce_fp_error, tr("Faster FRSQRTE and FRECPE"),
        tr("This option improves the speed of some approximate floating-point functions by using "
           "less accurate native approximations."));
    INSERT(Settings, cpuopt_unsafe_ignore_standard_fpcr,
           tr("Faster ASIMD instructions (32 bits only)"),
           tr("This option improves the speed of 32 bits ASIMD floating-point functions by running "
              "with incorrect rounding modes."));
    INSERT(Settings, cpuopt_unsafe_inaccurate_nan, tr("Inaccurate NaN handling"),
           tr("This option improves speed by removing NaN checking.\nPlease note this also reduces "
              "accuracy of certain floating-point instructions."));
    INSERT(Settings, cpuopt_unsafe_fastmem_check, tr("Disable address space checks"),
           tr("This option improves speed by eliminating a safety check before every memory "
              "operation.\nDisabling it may allow arbitrary code execution."));
    INSERT(
        Settings, cpuopt_unsafe_ignore_global_monitor, tr("Ignore global monitor"),
        tr("This option improves speed by relying only on the semantics of cmpxchg to ensure "
           "safety of exclusive access instructions.\nPlease note this may result in deadlocks and "
           "other race conditions."));

    // Renderer
    INSERT(Settings, renderer_backend, tr("API:"),
           tr("Changes the output graphics API.\nVulkan is recommended."));
    INSERT(Settings, vulkan_device, tr("Device:"),
           tr("This setting selects the GPU to use (Vulkan only)."));
    INSERT(Settings, graphics_path, tr("GPU backend:"),
           tr("How a Switch 2 game's graphics run.\n"
              "Emulated GPU: emulates the console's GPU (the default, works with every game).\n"
              "NVN-HLE: runs the game's NVN graphics calls directly on Vulkan (experimental; Switch 2 "
              "games only, needs more memory).\n"
              "Takes effect the next time a game starts."));
    INSERT(Settings, nvn_renderer, tr("NVN-HLE renderer:"),
           tr("The graphics API NVN-HLE draws with (only used when the GPU backend is NVN-HLE).\n"
              "Vulkan: the default; everything NVN-HLE can do works here.\n"
              "Direct3D 12: experimental and unfinished: it only clears and shows the window, the "
              "game's picture is not drawn yet.\n"
              "Takes effect the next time a game starts."));
    INSERT(Settings, nvn_upscaler, tr("Upscaler:"),
           tr("What upscales and smooths the picture under NVN-HLE (only used when the GPU "
              "backend is NVN-HLE).\n"
              "Console native: the game's own upscaling, as on a Switch 2: its upscaling "
              "network runs as the game ships it, and its DLSS calls use NVIDIA DLSS (FSR 1 "
              "without DLSS files).\n"
              "NVIDIA DLSS / DLAA: GeForce RTX cards, PC style: one DLSS pass from the 3D "
              "scene to the picture. Needs NVIDIA's Streamline and DLSS files: the status and "
              "download button show under this list. Without them FSR 1 or a plain copy is "
              "used.\n"
              "AMD FSR 1: spatial upscaling, no NVIDIA files needed.\n"
              "AMD FSR 3.1: temporal upscaling for the Vulkan backend, no NVIDIA files needed.\n"
              "Plain copy: no anti-aliasing at all, the picture is only stretched to size.\n"
              "Takes effect the next time a game starts."));
    INSERT(Settings, display_resolution, tr("Display resolution:"),
           tr("The display a docked Switch 2 game is told it is connected to. The game sizes its "
              "picture for it, as the console does with that TV or monitor.\n"
              "Auto: follows your monitor (the largest of 1080p, 1440p and 4K that fits).\n"
              "Only games that ask for the display size use it (Fire Emblem: Fortune's Weave, "
              "Fast Fusion); for others, such as Xenoblade Chronicles 2 and Ocarina of Time, it "
              "does nothing. Switch 1 games always see 1080p.\n"
              "Takes effect the next time a game starts."));
    INSERT(Settings, nvn_dlss_quality, tr("Scene quality:"),
           tr("The size the game draws its 3D scene at before the upscaler enlarges it, as a share "
              "of the picture's size (only used with NVN-HLE and NVIDIA DLSS / DLAA or AMD "
              "FSR 3.1).\n"
              "Native (DLAA): full size, DLSS only smooths edges (Fast Fusion, which otherwise "
              "asks for Performance in races); in Ocarina of Time the game's own size.\n"
              "With the upscaler at Console native the game keeps its own choice, as on a Switch "
              "2.\n"
              "Quality 66.7%, Balanced 58%, Performance 50%, Ultra Performance 33%: smaller is "
              "softer. It may not make the game faster.\n"
              "Supported games only: The Legend of Zelda: Ocarina of Time (Switch 2 version, one "
              "game version; it replaces the scene size of mods such as Max Resolution) and Fast "
              "Fusion. For any other game it does nothing.\n"
              "Takes effect the next time a game starts."));
    INSERT(Settings, nvn_dlss_temporal, tr("DLSS jitter and motion vectors (experimental)"),
           tr("Gives NVIDIA DLSS / DLAA what it needs to smooth edges over several frames: a tiny "
              "shift of the 3D scene every frame and the camera's movement.\nA still picture "
              "should look cleaner; moving characters can leave trails, and a wrong setup shows "
              "as shimmering.\nOnly used with NVN-HLE and the NVIDIA DLSS / DLAA upscaler. Takes "
              "effect the next time a game starts."));
    INSERT(Settings, resolution_setup, tr("Resolution:"),
           tr("Forces to render at a different resolution.\n"
              "The sizes shown are Fortune's Weave's picture in docked mode: at 1X it draws the\n"
              "3D scene at 720p and its DLSS upscales it to 1440p, and each step scales both.\n"
              "Higher resolutions require more VRAM and bandwidth.\n"
              "Options lower than 1X can cause artifacts."));
    INSERT(Settings, scaling_filter, tr("Window Adapting Filter:"), QString());
    INSERT(Settings, fsr_sharpening_slider, tr("FSR Sharpness:"),
           tr("Determines how sharpened the image will look using FSR's or SGSR's dynamic contrast."));
    INSERT(Settings, fefw_ultrawide, tr("Ultrawide 3440x1440 (21:9) for Fortune's Weave"),
           tr("Kompas9's ultrawide patch (v1.1, MIT): widens the 3D camera to 3440x1440 and keeps "
              "the HUD, menus and movies centred at 16:9, and stretches the picture to the window. "
              "For 21:9 monitors only; play fullscreen.\nOnly for game version 1.1.0. Takes effect "
              "when the game starts."));
    INSERT(Settings, oot_dynamic_fps, tr("Dynamic FPS for Ocarina of Time"),
           tr("Below 60 fps the game keeps its normal speed instead of running in slow motion: "
              "it steps by the real frame time (down to 20 fps). At 60 fps nothing changes.\nOnly "
              "for the Ocarina of Time (Switch 2) release it was made for. Takes effect at game start."));
    INSERT(Settings, oot_max_resolution, tr("Max resolution for Ocarina of Time"),
           tr("Turns the game's dynamic resolution off, so the 3D scene renders at the full output "
              "size (2560x1440 docked) instead of as low as 854x480. Keep the resolution at 1x "
              "with this on.\nOnly for the Ocarina of Time (Switch 2) release it was made for. "
              "Takes effect at game start."));
    INSERT(Settings, dk_single_interval, tr("Single-interval vsync for Donkey Kong Bananza"),
           tr("Presents every frame at the next 60 Hz vsync instead of the game's double-buffered "
              "30/20 fps steps, so a frame that takes 40 ms shows at 40 ms rather than 50 ms.\n"
              "Only for Donkey Kong Bananza. The game's speed may follow the frame rate."));
    INSERT(Settings, hdr_output, tr("HDR output (HDR10)"),
           tr("Shows the game in HDR on an HDR display. Turn on HDR in Windows first (Settings > "
              "Display > Use HDR).\nFire Emblem: Fortune's Weave then makes its own HDR picture: "
              "set its Brightness and UI Brightness in the game's options.\nWithout Windows HDR "
              "the picture stays SDR. Takes effect when a game starts."));
    INSERT(Settings, upscaler, tr("Upscaler:"),
           tr("What upscales the 3D picture of a Switch 2 game that uses DLSS (Fire Emblem: "
              "Fortune's Weave).\nAMD FSR 3.1: any graphics card; its sharpening follows FSR "
              "Sharpness.\nGame's own DLSS: the game's own small network, run as compute shaders "
              "(more work for the emulator).\nNVIDIA DLSS: GeForce RTX cards, the best picture. "
              "Needs NVIDIA's Streamline and DLSS files (not included): use the download button "
              "below.\nAMD FSR 4: AMD Radeon RX 7000/9000 cards; needs AMD's "
              "amd_fidelityfx_upscaler_vk.dll next to the emulator.\nNVIDIA DLSS and FSR 4 fall "
              "back to FSR 3.1 when they can't run. Takes effect when a game starts."));
    INSERT(Settings, upscaler_quality, tr("Upscaler quality:"),
           tr("How big the game's 3D scene is drawn before the upscaler brings it to the full "
              "picture (1440p docked at 1X).\nNative: the full size, with the upscaler only "
              "smoothing edges (DLAA with NVIDIA DLSS); the sharpest and the heaviest.\nUltra "
              "Quality, Quality, Balanced: 75%, 66% and 63% of the size.\nPerformance: 50%, the "
              "game's own 720p; the lightest.\nThe menus and text are always drawn at the full "
              "size. Applies at 1X resolution with AMD FSR 3.1, NVIDIA DLSS or AMD FSR 4; other "
              "resolutions and the game's own DLSS use Performance. Takes effect when a game "
              "starts."));
    INSERT(Settings, anti_aliasing, tr("Anti-Aliasing Method:"),
           tr("The anti-aliasing method to use.\nSMAA offers the best quality.\nFXAA "
              "can produce a more stable picture in lower resolutions."));
    // nvn-hle's own options: no rows until the graphics path gets its settings group.
    INSERT(Settings, nvn_in_pass_queries, QString(), QString());
    INSERT(Settings, nvn_pipeline_library, QString(), QString());
    INSERT(Settings, nvn_sync_diet, QString(), QString());
    INSERT(Settings, nvn_smart_bc, QString(), QString());
    INSERT(Settings, frame_gen_type, QString(), QString());
    INSERT(Settings, post_shader_chain, QString(), QString());
    INSERT(Settings, post_shader_preset, QString(), QString());
    INSERT(Settings, post_shader_enabled, tr("Enable post-processing effects"),
           tr("Applies post-processing effects to the final image."));
    INSERT(Settings, fullscreen_mode, tr("Fullscreen Mode:"),
           tr("The method used to render the window in fullscreen.\nBorderless offers the best "
              "compatibility with the on-screen keyboard that some games request for "
              "input.\nExclusive "
              "fullscreen may offer better performance and better Freesync/Gsync support."));
    INSERT(Settings, aspect_ratio, tr("Aspect Ratio:"),
           tr("Stretches the renderer to fit the specified aspect ratio.\nMost games only support "
              "16:9, so modifications are required to get other ratios.\nAlso controls the "
              "aspect ratio of captured screenshots."));
    INSERT(Settings, use_disk_shader_cache, tr("Use persistent pipeline cache"),
           tr("Allows saving shaders to storage for faster loading on following game "
              "boots.\nDisabling it is only intended for debugging."));
    INSERT(Settings, nvn_precompile_pipelines, tr("Precompile pipelines on first boot"),
           tr("Compiles the game's shader package before the first frame (currently Kirby Air "
              "Riders only).\nThe first boot takes several minutes, but is recommended for smooth "
              "gameplay without shader stutter.\nDisable to skip precompiling and compile shaders "
              "during gameplay instead."));
    INSERT(
        Settings, use_asynchronous_gpu_emulation, tr("Use asynchronous GPU emulation"),
        tr("Uses an extra CPU thread for rendering.\nThis option should always remain enabled."));
    INSERT(Settings, nvdec_emulation, tr("NVDEC emulation:"),
           tr("Specifies how videos should be decoded.\nIt can either use the CPU or the GPU for "
              "decoding, or perform no decoding at all (black screen on videos).\n"
              "In most cases, GPU decoding provides the best performance."));
    INSERT(Settings, accelerate_astc, tr("ASTC Decoding Method:"),
           tr("This option controls how ASTC textures should be decoded.\n"
              "CPU: Use the CPU for decoding.\n"
              "GPU: Use the GPU's compute shaders to decode ASTC textures (recommended).\n"
              "CPU Asynchronously: Use the CPU to decode ASTC textures on demand. Eliminates"
              "ASTC decoding\nstuttering but may present artifacts."));
    INSERT(Settings, astc_recompression, tr("ASTC Recompression Method:"),
           tr("Most GPUs lack support for ASTC textures and must decompress to an "
              "intermediate format: RGBA8.\n"
              "BC1/BC3: The intermediate format will be recompressed to BC1 or BC3 format,\n"
              " saving VRAM but degrading image quality. With ASTC decoding on the GPU, the GPU\n"
              " recompresses them too.\n"
              "Smart BC: each texture in the BC format its channels need (BC1 opaque colour,\n"
              " BC4 grey, BC5 grey with alpha, BC3 the rest), recompressed on the GPU (Vulkan).\n"
              " Less VRAM than BC3 at the same quality or better. Without the GPU, as Auto.\n"
              "Auto: BC3 when the GPU recompresses (Vulkan), otherwise Uncompressed where the\n"
              " video memory allows it."));
    INSERT(Settings, frame_pacing_mode, tr("Frame Pacing Mode (Vulkan only)"),
           tr("Controls how the emulator manages frame pacing to reduce stuttering and make the "
              "frame rate smoother and more consistent."));
    INSERT(Settings, vram_usage_mode, tr("VRAM Usage Mode:"),
           tr("Selects whether the emulator should prefer to conserve memory or make maximum usage "
              "of available video memory for performance.\nAggressive mode may impact performance "
              "of other applications such as recording software."));
    INSERT(Settings, skip_cpu_inner_invalidation, tr("Skip CPU Inner Invalidation"),
           tr("Skips certain cache invalidations during memory updates, reducing CPU usage and "
              "improving latency. This may cause soft-crashes."));
    INSERT(Settings, vsync_mode, tr("VSync Mode:"),
           tr("FIFO (VSync) does not drop frames or exhibit tearing but is limited by the screen "
              "refresh rate.\nFIFO Relaxed allows tearing as it recovers from a slow down.\n"
              "Mailbox can have lower latency than FIFO and does not tear but may drop "
              "frames.\nImmediate (no synchronization) presents whatever is available and can "
              "exhibit tearing."));
    INSERT(Settings, bg_red, QString(), QString());
    INSERT(Settings, bg_green, QString(), QString());
    INSERT(Settings, bg_blue, QString(), QString());

    // Renderer (Advanced Graphics)
    INSERT(Settings, use_asynchronous_gpu_emulation, QString(), QString());

    INSERT(Settings, sync_memory_operations, tr("Sync Memory Operations"),
           tr("Ensures data consistency between compute and memory operations.\nThis option fixes "
              "issues in games, but may degrade performance.\nUnreal Engine 4 games often see the "
              "most significant changes thereof."));
    INSERT(Settings, async_presentation, tr("Enable asynchronous presentation (Vulkan only)"),
           tr("Slightly improves performance by moving presentation to a separate CPU thread."));
    INSERT(
        Settings, renderer_force_max_clock, tr("Force maximum clocks (Vulkan only)"),
        tr("Runs work in the background while waiting for graphics commands to keep the GPU from "
           "lowering its clock speed."));
    INSERT(Settings, max_anisotropy, tr("Anisotropic Filtering:"),
           tr("Controls the quality of texture rendering at oblique angles.\nSafe to set at 16x on "
              "most GPUs."));
    INSERT(Settings, gpu_accuracy, tr("GPU Mode:"),
           tr("Controls the GPU emulation mode.\nMost games render fine with Fast, but Accurate is still "
              "required for some.\nParticles tend to only render correctly with Accurate mode."));
    INSERT(Settings, dma_accuracy, tr("DMA Accuracy:"),
           tr("Controls the DMA read mode.\nUnsafe is faster, while Safe is more stable and can fix issues in some games.\nDefault follows the GPU Accuracy setting."));
    INSERT(Settings, gpu_fence_behavior, tr("GPU Fence Behavior:"),
           tr("Controls the GPU fence synchronization behavior.\nImmediate is the fastest option, but can introduce some issues.\nBalanced offers better compatibility and may fix issues in some games.\nAccurate further improves compatibility at the cost of some performance.\nDefault follows the GPU Mode setting."));
    INSERT(Settings, use_asynchronous_shaders, tr("Enable asynchronous shader compilation"),
           tr("May reduce shader stutter."));
    INSERT(Settings, gpu_clock, tr("GPU Clocks"),
           tr("Makes the game believe GPU work finishes faster than it does, so it stops lowering "
              "resolution and render distance to fit the Switch's clocks."));
    INSERT(Settings, gpu_unswizzle_enabled, tr("GPU Unswizzle"),
           tr("Accelerates BCn 3D texture decoding using GPU compute.\n"
              "Disable if experiencing crashes or graphical glitches."));
    INSERT(Settings, gpu_unswizzle_texture_size, tr("GPU Unswizzle Max Texture Size"),
           tr("Sets the maximum size (MiB) for GPU-based texture unswizzling.\n"
              "While the GPU is faster for medium and large textures, the CPU may be more "
              "efficient for very small ones.\n"
              "Adjust this to find the balance between GPU acceleration and CPU overhead."));
    INSERT(Settings, gpu_unswizzle_stream_size, tr("GPU Unswizzle Stream Size"),
           tr("Sets the maximum amount of texture data (in MiB) processed per frame.\n"
              "Higher values can reduce stutter during texture loading but may impact frame "
              "consistency."));
    INSERT(Settings, gpu_unswizzle_chunk_size, tr("GPU Unswizzle Chunk Size"),
           tr("Determines the number of depth slices processed in a single dispatch.\n"
              "Increasing this can improve throughput on high-end GPUs but may cause TDR or driver "
              "timeouts on weaker hardware."));

    INSERT(Settings, rebuild_stale_pipeline_cache, tr("Rebuild shaders after an update"),
           tr("After an emulator update, shaders saved by the older version are built again "
              "while the game loads, so they do not compile during play.\nThe first launch "
              "after an update takes longer. Turn this off if graphics look wrong after an "
              "update; saved shaders from older versions are then ignored as before."));
    INSERT(Settings, use_vulkan_driver_pipeline_cache, tr("Use Vulkan pipeline cache"),
           tr("Enables GPU vendor-specific pipeline cache.\nThis option can improve shader loading "
              "time significantly in cases where the Vulkan driver does not store pipeline cache "
              "files internally."));
    INSERT(Settings, enable_compute_pipelines, tr("Enable Compute Pipelines (Intel Vulkan Only)"),
           tr("Required by some games.\nThis setting only exists for Intel "
              "proprietary drivers and may crash if enabled.\nCompute pipelines are always enabled "
              "on all other drivers."));
    INSERT(
        Settings, use_reactive_flushing, tr("Enable Reactive Flushing"),
        tr("Uses reactive flushing instead of predictive flushing, allowing more accurate memory "
           "syncing."));
    INSERT(Settings, use_video_framerate, tr("Sync to framerate of video playback"),
           tr("Run the game at normal speed during video playback, even when the framerate is "
              "unlocked."));
    INSERT(Settings, barrier_feedback_loops, tr("Barrier feedback loops"),
           tr("Improves rendering of transparency effects in specific games."));
    INSERT(Settings, enable_buffer_history, tr("Enable buffer history"),
           tr("Enables access to previous buffer states.\nThis option may improve rendering "
              "quality and performance consistency in some games."));
    INSERT(Settings, fix_bloom_effects, tr("Fix bloom effects"), tr("Removes bloom in Burnout."));

    // Renderer (Extensions)
    INSERT(Settings, dyna_state, tr("Extended Dynamic State"),
           tr("Controls the number of features that can be used in Extended Dynamic State.\n"
              "Higher states allow for more features and can increase performance, but may cause "
              "additional graphical issues."));

    INSERT(Settings, vertex_input_dynamic_state, tr("Vertex Input Dynamic State"),
           tr("Enables vertex input dynamic state feature for better quality and performance."));

    INSERT(
        Settings, sample_shading, tr("Sample Shading"),
        tr("Allows the fragment shader to execute per sample in a multi-sampled fragment "
           "instead of once per fragment. Improves graphics quality at the cost of performance.\n"
           "Higher values improve quality but degrade performance."));

    // Renderer (Debug)

    // System
    INSERT(Settings, rng_seed, tr("RNG Seed"),
           tr("Controls the seed of the random number generator.\nMainly used for speedrunning."));
    INSERT(Settings, rng_seed_enabled, QString(), QString());
    INSERT(Settings, device_name, tr("Device Name"), tr("The name of the console."));
    INSERT(Settings, program_args, tr("Homebrew Args"),
           tr("Command-line arguments passed to homebrew at launch (e.g. -noglsl)."));
    INSERT(Settings, custom_rtc, tr("Custom RTC Date:"),
           tr("This option allows to change the clock of the console.\n"
              "Can be used to manipulate time in games."));
    INSERT(Settings, custom_rtc_enabled, QString(), QString());
    INSERT(Settings, custom_rtc_offset, QStringLiteral(" "),
           tr("The number of seconds from the current unix time"));
    INSERT(Settings, language_index, tr("Language:"),
           tr("This option can be overridden when region setting is auto-select"));
    INSERT(Settings, region_index, tr("Region:"), tr("The region of the console."));
    INSERT(Settings, time_zone_index, tr("Time Zone:"), tr("The time zone of the console."));
    INSERT(Settings, sound_index, tr("Sound Output Mode:"), QString());
    INSERT(Settings, use_docked_mode, tr("Console Mode:"),
           tr("Selects if the console is in Docked or Handheld mode.\nGames will change "
              "their resolution, details and supported controllers and depending on this setting.\n"
              "Setting to Handheld can help improve performance for low end systems."));
    INSERT(Settings, current_user, QString(), QString());

    // Controls

    // Data Storage

    // Debugging

    // Debugging Graphics

    // Network

    // Web Service

    // Ui

    // Ui General
    INSERT(UISettings, select_user_on_boot, tr("Prompt for user profile on boot"),
           tr("Useful if multiple people use the same PC."));
    INSERT(UISettings, pause_when_in_background, tr("Pause when not in focus"),
           tr("Pauses emulation when focusing on other windows."));
    INSERT(UISettings, confirm_before_stopping, tr("Confirm before stopping emulation"),
           tr("Overrides prompts asking to confirm stopping the emulation.\nEnabling "
              "it bypasses such prompts and directly exits the emulation."));
    INSERT(UISettings, hide_mouse, tr("Hide mouse on inactivity"),
           tr("Hides the mouse after 2.5s of inactivity."));

    // Linux
    INSERT(UISettings, enable_gamemode, tr("Enable Gamemode"), QString());
#ifdef __unix__
    INSERT(UISettings, gui_force_x11, tr("Force X11 as Graphics Backend"), QString());
    INSERT(UISettings, gui_hide_backend_warning, QString(), QString());
#endif

    // Ui Debugging

    // Ui Multiplayer

    // Ui Games list

#undef INSERT

    return translations;
}

std::unique_ptr<ComboboxTranslationMap> ComboboxEnumeration(QObject* parent) {
    std::unique_ptr<ComboboxTranslationMap> translations =
        std::make_unique<ComboboxTranslationMap>();
    const auto& tr = [](const char* text, const char* context = "") {
        return QCoreApplication::translate("ConfigurationShared", text, context);
    };

#define PAIR(ENUM, VALUE, TRANSLATION) {static_cast<u32>(Settings::ENUM::VALUE), (TRANSLATION)}

    // Intentionally skipping VSyncMode to let the UI fill that one out
    translations->insert({Settings::EnumMetadata<Settings::AppletMode>::Index(),
                          {
                              PAIR(AppletMode, HLE, tr("Custom frontend")),
                              PAIR(AppletMode, LLE, tr("Real applet")),
                              PAIR(AppletMode, Disabled, tr("Disabled")),
                          }});

    translations->insert({Settings::EnumMetadata<Settings::SpirvOptimizeMode>::Index(),
                          {
                              PAIR(SpirvOptimizeMode, Never, tr("Never")),
                              PAIR(SpirvOptimizeMode, OnLoad, tr("On Load")),
                              PAIR(SpirvOptimizeMode, Always, tr("Always")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::AstcDecodeMode>::Index(),
                          {
                              PAIR(AstcDecodeMode, Cpu, tr("CPU")),
                              PAIR(AstcDecodeMode, Gpu, tr("GPU")),
                              PAIR(AstcDecodeMode, CpuAsynchronous, tr("CPU Asynchronous")),
                          }});
    translations->insert(
        {Settings::EnumMetadata<Settings::AstcRecompression>::Index(),
         {
             PAIR(AstcRecompression, Smart, tr("Smart BC (BC1/BC3/BC4/BC5 per texture)")),
             PAIR(AstcRecompression, Auto, tr("Auto (BC3, re-compressed on the GPU)")),
             PAIR(AstcRecompression, Uncompressed, tr("Uncompressed (Best quality)")),
             PAIR(AstcRecompression, Bc1, tr("BC1 (Low quality)")),
             PAIR(AstcRecompression, Bc3, tr("BC3 (Medium quality)")),
         }});
    translations->insert({Settings::EnumMetadata<Settings::GraphicsPath>::Index(),
                          {
                              PAIR(GraphicsPath, Emulated, tr("Emulated GPU")),
                              PAIR(GraphicsPath, Hle, tr("NVN-HLE (experimental)")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::NvnRenderer>::Index(),
                          {
                              PAIR(NvnRenderer, Vulkan, tr("Vulkan")),
                              PAIR(NvnRenderer, D3D12, tr("Direct3D 12 (experimental)")),
                          }});
    translations->insert(
        {Settings::EnumMetadata<Settings::NvnUpscaler>::Index(),
         {
             PAIR(NvnUpscaler, Auto, tr("Console native (the game's own upscaling)")),
             PAIR(NvnUpscaler, Dlss, tr("NVIDIA DLSS / DLAA (GeForce RTX)")),
             PAIR(NvnUpscaler, Fsr1, tr("AMD FSR 1")),
             PAIR(NvnUpscaler, Copy, tr("Plain copy (no anti-aliasing)")),
             PAIR(NvnUpscaler, Fsr3, tr("AMD FSR 3.1")),
         }});
    translations->insert({Settings::EnumMetadata<Settings::DisplayResolution>::Index(),
                          {
                              PAIR(DisplayResolution, Auto, tr("Auto (match the monitor)")),
                              PAIR(DisplayResolution, Fhd1080, tr("1080p")),
                              PAIR(DisplayResolution, Qhd1440, tr("1440p")),
                              PAIR(DisplayResolution, Uhd2160, tr("4K (2160p)")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::NvnDlssQuality>::Index(),
                          {
                              PAIR(NvnDlssQuality, Native, tr("Native (DLAA)")),
                              PAIR(NvnDlssQuality, Quality, tr("Quality (66.7%)")),
                              PAIR(NvnDlssQuality, Balanced, tr("Balanced (58%)")),
                              PAIR(NvnDlssQuality, Performance, tr("Performance (50%)")),
                              PAIR(NvnDlssQuality, UltraPerformance,
                                   tr("Ultra Performance (33%)")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::FramePacingMode>::Index(),
                          {
                              PAIR(FramePacingMode, Target_Auto, tr("Auto")),
                              PAIR(FramePacingMode, Target_30, tr("30 FPS")),
                              PAIR(FramePacingMode, Target_60, tr("60 FPS")),
                              PAIR(FramePacingMode, Target_90, tr("90 FPS")),
                              PAIR(FramePacingMode, Target_120, tr("120 FPS")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::Upscaler>::Index(),
                          {
                              PAIR(Upscaler, Fsr3, tr("AMD FSR 3.1 (any card)")),
                              PAIR(Upscaler, GameDlss, tr("Game's own DLSS")),
                              PAIR(Upscaler, NvidiaDlss, tr("NVIDIA DLSS (GeForce RTX)")),
                              PAIR(Upscaler, Fsr4, tr("AMD FSR 4 (Radeon RX 7000/9000)")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::UpscalerQuality>::Index(),
                          {
                              PAIR(UpscalerQuality, Native, tr("Native (DLAA with DLSS)")),
                              PAIR(UpscalerQuality, UltraQuality, tr("Ultra Quality")),
                              PAIR(UpscalerQuality, Quality, tr("Quality")),
                              PAIR(UpscalerQuality, Balanced, tr("Balanced")),
                              PAIR(UpscalerQuality, Performance, tr("Performance")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::VramUsageMode>::Index(),
                          {
                              PAIR(VramUsageMode, Conservative, tr("Conservative")),
                              PAIR(VramUsageMode, Aggressive, tr("Aggressive")),
                          }});
    translations->insert(
        {Settings::EnumMetadata<Settings::RendererBackend>::Index(),
         {PAIR(RendererBackend, Vulkan, tr("Vulkan")),
#ifdef HAS_OPENGL
          PAIR(RendererBackend, OpenGL_GLSL, tr("OpenGL GLSL")),
          PAIR(RendererBackend, OpenGL_GLASM, tr("OpenGL GLASM (Assembly Shaders, NVIDIA Only)")),
          PAIR(RendererBackend, OpenGL_SPIRV, tr("OpenGL SPIR-V (Experimental, AMD/Mesa Only)")),
#endif
          PAIR(RendererBackend, Null, tr("Null"))}});
    translations->insert({Settings::EnumMetadata<Settings::GpuAccuracy>::Index(),
                          {
                              PAIR(GpuAccuracy, Low, tr("Fast")),
                              PAIR(GpuAccuracy, High, tr("Accurate")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::DmaAccuracy>::Index(),
                          {
                              PAIR(DmaAccuracy, Default, tr("Default")),
                              PAIR(DmaAccuracy, Unsafe, tr("Unsafe (fast)")),
                              PAIR(DmaAccuracy, Safe, tr("Safe (stable)")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::GpuFenceBehavior>::Index(),
                          {
                              PAIR(GpuFenceBehavior, Default, tr("Default")),
                              PAIR(GpuFenceBehavior, Immediate, tr("Immediate")),
                              PAIR(GpuFenceBehavior, Balanced, tr("Balanced")),
                              PAIR(GpuFenceBehavior, Accurate, tr("Accurate")),
                          }});
    translations->insert(
        {Settings::EnumMetadata<Settings::CpuAccuracy>::Index(),
         {
             PAIR(CpuAccuracy, Auto, tr("Auto")),
             PAIR(CpuAccuracy, Accurate, tr("Accurate")),
             PAIR(CpuAccuracy, Unsafe, tr("Unsafe")),
             PAIR(CpuAccuracy, Paranoid, tr("Paranoid (disables most optimizations)")),
             PAIR(CpuAccuracy, Debugging, tr("Debugging")),
         }});
    translations->insert({Settings::EnumMetadata<Settings::CpuBackend>::Index(),
                          {
                              PAIR(CpuBackend, Dynarmic, tr("Dynarmic NX2")),
                              PAIR(CpuBackend, Nce, tr("NCE")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::JitCache>::Index(),
                          {
                              PAIR(JitCache, Off, tr("Off")),
                              PAIR(JitCache, Translations, tr("Translations")),
                              PAIR(JitCache, TranslationsAndCode, tr("Translations + x64 code")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::JitPrecompile>::Index(),
                          {
                              PAIR(JitPrecompile, Off, tr("Off")),
                              PAIR(JitPrecompile, PlayedAreas, tr("Previously played areas")),
                              PAIR(JitPrecompile, EntireGame, tr("Entire game")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::FullscreenMode>::Index(),
                          {
                              PAIR(FullscreenMode, Borderless, tr("Borderless Windowed")),
                              PAIR(FullscreenMode, Exclusive, tr("Exclusive Fullscreen")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::NvdecEmulation>::Index(),
                          {
                              PAIR(NvdecEmulation, Off, tr("No Video Output")),
                              PAIR(NvdecEmulation, Cpu, tr("CPU Video Decoding")),
                              PAIR(NvdecEmulation, Gpu, tr("GPU Video Decoding (Default)")),
                          }});
    translations->insert(
        {Settings::EnumMetadata<Settings::ResolutionSetup>::Index(),
         {
             PAIR(ResolutionSetup, Res1_4X, tr("0.25X (360p) [EXPERIMENTAL]")),
             PAIR(ResolutionSetup, Res1_2X, tr("0.5X (720p) [EXPERIMENTAL]")),
             PAIR(ResolutionSetup, Res3_4X, tr("0.75X (1080p) [EXPERIMENTAL]")),
             PAIR(ResolutionSetup, Res1X, tr("1X (1440p, native)")),
             PAIR(ResolutionSetup, Res5_4X, tr("1.25X (1800p) [EXPERIMENTAL]")),
             PAIR(ResolutionSetup, Res3_2X, tr("1.5X (2160p, 4K) [EXPERIMENTAL]")),
             PAIR(ResolutionSetup, Res2X, tr("2X (2880p, 5K)")),
             PAIR(ResolutionSetup, Res3X, tr("3X (4320p, 8K)")),
             PAIR(ResolutionSetup, Res4X, tr("4X (5760p)")),
             PAIR(ResolutionSetup, Res5X, tr("5X (7200p)")),
             PAIR(ResolutionSetup, Res6X, tr("6X (8640p)")),
             PAIR(ResolutionSetup, Res7X, tr("7X (10080p)")),
             PAIR(ResolutionSetup, Res8X, tr("8X (11520p)")),
         }});
    translations->insert({Settings::EnumMetadata<Settings::ScalingFilter>::Index(),
                          {
                              PAIR(ScalingFilter, NearestNeighbor, tr("Nearest Neighbor")),
                              PAIR(ScalingFilter, Bilinear, tr("Bilinear")),
                              PAIR(ScalingFilter, Bicubic, tr("Bicubic")),
                              PAIR(ScalingFilter, Gaussian, tr("Gaussian")),
                              PAIR(ScalingFilter, Lanczos, tr("Lanczos")),
                              PAIR(ScalingFilter, ScaleForce, tr("ScaleForce")),
                              PAIR(ScalingFilter, Fsr, tr("AMD FidelityFX Super Resolution")),
                              PAIR(ScalingFilter, Area, tr("Area")),
                              PAIR(ScalingFilter, Mmpx, tr("MMPX")),
                              PAIR(ScalingFilter, ZeroTangent, tr("Zero-Tangent")),
                              PAIR(ScalingFilter, BSpline, tr("B-Spline")),
                              PAIR(ScalingFilter, Mitchell, tr("Mitchell")),
                              PAIR(ScalingFilter, Spline1, tr("Spline-1")),
                              PAIR(ScalingFilter, Sgsr, tr("Snapdragon Game Super Resolution")),
                              PAIR(ScalingFilter, SgsrEdge, tr("Snapdragon Game Super Resolution EdgeDir")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::AntiAliasing>::Index(),
                          {
                              PAIR(AntiAliasing, None, tr("None")),
                              PAIR(AntiAliasing, Fxaa, tr("FXAA")),
                              PAIR(AntiAliasing, Smaa, tr("SMAA")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::AspectRatio>::Index(),
                          {
                              PAIR(AspectRatio, R16_9, tr("Default (16:9)")),
                              PAIR(AspectRatio, R4_3, tr("Force 4:3")),
                              PAIR(AspectRatio, R21_9, tr("Force 21:9")),
                              PAIR(AspectRatio, R16_10, tr("Force 16:10")),
                              PAIR(AspectRatio, Stretch, tr("Stretch to Window")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::AnisotropyMode>::Index(),
                          {
                              PAIR(AnisotropyMode, Automatic, tr("Automatic")),
                              PAIR(AnisotropyMode, Default, tr("Default")),
                              PAIR(AnisotropyMode, X2, tr("2x")),
                              PAIR(AnisotropyMode, X4, tr("4x")),
                              PAIR(AnisotropyMode, X8, tr("8x")),
                              PAIR(AnisotropyMode, X16, tr("16x")),
                          }});
    translations->insert(
        {Settings::EnumMetadata<Settings::Language>::Index(),
         {
             PAIR(Language, Japanese, tr("Japanese (日本語)")),
             PAIR(Language, EnglishAmerican, tr("American English")),
             PAIR(Language, French, tr("French (français)")),
             PAIR(Language, German, tr("German (Deutsch)")),
             PAIR(Language, Italian, tr("Italian (italiano)")),
             PAIR(Language, Spanish, tr("Spanish (español)")),
             PAIR(Language, Chinese, tr("Chinese")),
             PAIR(Language, Korean, tr("Korean (한국어)")),
             PAIR(Language, Dutch, tr("Dutch (Nederlands)")),
             PAIR(Language, Portuguese, tr("Portuguese (português)")),
             PAIR(Language, Russian, tr("Russian (Русский)")),
             PAIR(Language, Taiwanese, tr("Taiwanese")),
             PAIR(Language, EnglishBritish, tr("British English")),
             PAIR(Language, FrenchCanadian, tr("Canadian French")),
             PAIR(Language, SpanishLatin, tr("Latin American Spanish")),
             PAIR(Language, ChineseSimplified, tr("Simplified Chinese")),
             PAIR(Language, ChineseTraditional, tr("Traditional Chinese (正體中文)")),
             PAIR(Language, PortugueseBrazilian, tr("Brazilian Portuguese (português do Brasil)")),
             PAIR(Language, Polish, tr("Polish (polska)")),
             PAIR(Language, Thai, tr("Thai (แบบไทย)")),
         }});
    translations->insert({Settings::EnumMetadata<Settings::Region>::Index(),
                          {
                              PAIR(Region, Japan, tr("Japan")),
                              PAIR(Region, Usa, tr("USA")),
                              PAIR(Region, Europe, tr("Europe")),
                              PAIR(Region, Australia, tr("Australia")),
                              PAIR(Region, China, tr("China")),
                              PAIR(Region, Korea, tr("Korea")),
                              PAIR(Region, Taiwan, tr("Taiwan")),
                          }});
    translations->insert(
        {Settings::EnumMetadata<Settings::TimeZone>::Index(),
         {
             {static_cast<u32>(Settings::TimeZone::Auto),
              tr("Auto (%1)", "Auto select time zone")
                  .arg(QString::fromStdString(
                      Settings::GetTimeZoneString(Settings::TimeZone::Auto)))},
             {static_cast<u32>(Settings::TimeZone::Default),
              tr("Default (%1)", "Default time zone")
                  .arg(QString::fromStdString(Common::TimeZone::GetDefaultTimeZone()))},
             PAIR(TimeZone, Cet, tr("CET")),
             PAIR(TimeZone, Cst6Cdt, tr("CST6CDT")),
             PAIR(TimeZone, Cuba, tr("Cuba")),
             PAIR(TimeZone, Eet, tr("EET")),
             PAIR(TimeZone, Egypt, tr("Egypt")),
             PAIR(TimeZone, Eire, tr("Eire")),
             PAIR(TimeZone, Est, tr("EST")),
             PAIR(TimeZone, Est5Edt, tr("EST5EDT")),
             PAIR(TimeZone, Gb, tr("GB")),
             PAIR(TimeZone, GbEire, tr("GB-Eire")),
             PAIR(TimeZone, Gmt, tr("GMT")),
             PAIR(TimeZone, GmtPlusZero, tr("GMT+0")),
             PAIR(TimeZone, GmtMinusZero, tr("GMT-0")),
             PAIR(TimeZone, GmtZero, tr("GMT0")),
             PAIR(TimeZone, Greenwich, tr("Greenwich")),
             PAIR(TimeZone, Hongkong, tr("Hongkong")),
             PAIR(TimeZone, Hst, tr("HST")),
             PAIR(TimeZone, Iceland, tr("Iceland")),
             PAIR(TimeZone, Iran, tr("Iran")),
             PAIR(TimeZone, Israel, tr("Israel")),
             PAIR(TimeZone, Jamaica, tr("Jamaica")),
             PAIR(TimeZone, Japan, tr("Japan")),
             PAIR(TimeZone, Kwajalein, tr("Kwajalein")),
             PAIR(TimeZone, Libya, tr("Libya")),
             PAIR(TimeZone, Met, tr("MET")),
             PAIR(TimeZone, Mst, tr("MST")),
             PAIR(TimeZone, Mst7Mdt, tr("MST7MDT")),
             PAIR(TimeZone, Navajo, tr("Navajo")),
             PAIR(TimeZone, Nz, tr("NZ")),
             PAIR(TimeZone, NzChat, tr("NZ-CHAT")),
             PAIR(TimeZone, Poland, tr("Poland")),
             PAIR(TimeZone, Portugal, tr("Portugal")),
             PAIR(TimeZone, Prc, tr("PRC")),
             PAIR(TimeZone, Pst8Pdt, tr("PST8PDT")),
             PAIR(TimeZone, Roc, tr("ROC")),
             PAIR(TimeZone, Rok, tr("ROK")),
             PAIR(TimeZone, Singapore, tr("Singapore")),
             PAIR(TimeZone, Turkey, tr("Turkey")),
             PAIR(TimeZone, Uct, tr("UCT")),
             PAIR(TimeZone, Universal, tr("Universal")),
             PAIR(TimeZone, Utc, tr("UTC")),
             PAIR(TimeZone, WSu, tr("W-SU")),
             PAIR(TimeZone, Wet, tr("WET")),
             PAIR(TimeZone, Zulu, tr("Zulu")),
         }});
    translations->insert({Settings::EnumMetadata<Settings::AudioMode>::Index(),
                          {
                              PAIR(AudioMode, Mono, tr("Mono")),
                              PAIR(AudioMode, Stereo, tr("Stereo")),
                              PAIR(AudioMode, Surround, tr("Surround")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::MemoryLayout>::Index(),
                          {
                              PAIR(MemoryLayout, Memory_4Gb, tr("4GB DRAM (Default)")),
                              PAIR(MemoryLayout, Memory_6Gb, tr("6GB DRAM (Unsafe)")),
                              PAIR(MemoryLayout, Memory_8Gb, tr("8GB DRAM")),
                              PAIR(MemoryLayout, Memory_10Gb, tr("10GB DRAM (Unsafe)")),
                              PAIR(MemoryLayout, Memory_12Gb, tr("12GB DRAM (Unsafe)")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::ConsoleMode>::Index(),
                          {
                              PAIR(ConsoleMode, Docked, tr("Docked")),
                              PAIR(ConsoleMode, Handheld, tr("Handheld")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::CpuClock>::Index(),
                          {
                              PAIR(CpuClock, Normal, tr("Normal")),
                              PAIR(CpuClock, Boost, tr("Boost")),
                              PAIR(CpuClock, Overclock, tr("Overclock")),
                          }});
    translations->insert(
        {Settings::EnumMetadata<Settings::ConfirmStop>::Index(),
         {
             PAIR(ConfirmStop, Ask_Always, tr("Always ask (Default)")),
             PAIR(ConfirmStop, Ask_Based_On_Game, tr("Only if game specifies not to stop")),
             PAIR(ConfirmStop, Ask_Never, tr("Never ask")),
         }});
    translations->insert({Settings::EnumMetadata<Settings::GpuClock>::Index(),
                          {
                              PAIR(GpuClock, Normal, tr("Normal")),
                              PAIR(GpuClock, Boost, tr("Boost")),
                              PAIR(GpuClock, Overclock, tr("Overclock")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::GpuUnswizzleSize>::Index(),
                          {
                              PAIR(GpuUnswizzleSize, VerySmall, tr("Very Small (16 MB)")),
                              PAIR(GpuUnswizzleSize, Small, tr("Small (32 MB)")),
                              PAIR(GpuUnswizzleSize, Normal, tr("Normal (128 MB)")),
                              PAIR(GpuUnswizzleSize, Large, tr("Large (256 MB)")),
                              PAIR(GpuUnswizzleSize, VeryLarge, tr("Very Large (512 MB)")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::GpuUnswizzle>::Index(),
                          {
                              PAIR(GpuUnswizzle, VeryLow, tr("Very Low (4 MB)")),
                              PAIR(GpuUnswizzle, Low, tr("Low (8 MB)")),
                              PAIR(GpuUnswizzle, Normal, tr("Normal (16 MB)")),
                              PAIR(GpuUnswizzle, Medium, tr("Medium (32 MB)")),
                              PAIR(GpuUnswizzle, High, tr("High (64 MB)")),
                          }});
    translations->insert({Settings::EnumMetadata<Settings::GpuUnswizzleChunk>::Index(),
                          {
                              PAIR(GpuUnswizzleChunk, VeryLow, tr("Very Low (32)")),
                              PAIR(GpuUnswizzleChunk, Low, tr("Low (64)")),
                              PAIR(GpuUnswizzleChunk, Normal, tr("Normal (128)")),
                              PAIR(GpuUnswizzleChunk, Medium, tr("Medium (256)")),
                              PAIR(GpuUnswizzleChunk, High, tr("High (512)")),
                          }});

    translations->insert({Settings::EnumMetadata<Settings::ExtendedDynamicState>::Index(),
                          {
                              PAIR(ExtendedDynamicState, Disabled, tr("Disabled")),
                              PAIR(ExtendedDynamicState, EDS1, tr("ExtendedDynamicState 1")),
                              PAIR(ExtendedDynamicState, EDS2, tr("ExtendedDynamicState 2")),
                              PAIR(ExtendedDynamicState, EDS3, tr("ExtendedDynamicState 3")),
                          }});

    translations->insert({Settings::EnumMetadata<Settings::GameListMode>::Index(),
                          {
                              PAIR(GameListMode, TreeView, tr("Tree View")),
                              PAIR(GameListMode, GridView, tr("Grid View")),
                          }});

#undef PAIR
#undef CTX_PAIR

    return translations;
}
} // namespace ConfigurationShared
