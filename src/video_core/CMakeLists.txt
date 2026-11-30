# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: 2018 yuzu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

add_subdirectory(host_shaders)
add_subdirectory(gpu_logging)

if(LIBVA_FOUND)
    set_source_files_properties(host1x/ffmpeg.cpp
        PROPERTIES COMPILE_DEFINITIONS LIBVA_FOUND=1)
    list(APPEND FFmpeg_LIBRARIES ${LIBVA_LIBRARIES})
endif()

add_library(video_core STATIC
    nx2_debug_control.cpp
    nx2_debug_control.h
    n2den_debug_control.cpp
    n2den_debug_control.h
    native_census.cpp
    native_census.h
    buffer_cache/buffer_base.h
    buffer_cache/buffer_cache_base.h
    buffer_cache/buffer_cache.cpp
    buffer_cache/buffer_cache.h
    buffer_cache/memory_tracker_base.h
    buffer_cache/usage_tracker.h
    buffer_cache/virtual_range_cache.h
    buffer_cache/word_manager.h
    cache_types.h
    capture.h
    cdma_pusher.cpp
    cdma_pusher.h
    compatible_formats.cpp
    compatible_formats.h
    control/channel_state.cpp
    control/channel_state.h
    control/channel_state_cache.cpp
    control/channel_state_cache.h
    control/scheduler.cpp
    control/scheduler.h
    delayed_destruction_ring.h
    dirty_flags.cpp
    dirty_flags.h
    dma_pusher.cpp
    dma_pusher.h
    engines/sw_blitter/blitter.cpp
    engines/sw_blitter/blitter.h
    engines/sw_blitter/converter.cpp
    engines/sw_blitter/converter.h
    engines/const_buffer_info.h
    engines/draw_manager.cpp
    engines/engine_interface.h
    engines/engine_upload.cpp
    engines/engine_upload.h
    engines/fermi_2d.cpp
    engines/fermi_2d.h
    engines/kepler_compute.cpp
    engines/kepler_compute.h
    engines/kepler_memory.cpp
    engines/kepler_memory.h
    engines/maxwell_3d.cpp
    engines/maxwell_3d.h
    engines/maxwell_dma.cpp
    engines/maxwell_dma.h
    engines/puller.cpp
    engines/puller.h
    framebuffer_config.cpp
    framebuffer_config.h
    fsr.cpp
    fsr.h
    host1x/codecs/decoder.cpp
    host1x/codecs/decoder.h
    host1x/codecs/h264.cpp
    host1x/codecs/h264.h
    host1x/codecs/vp8.cpp
    host1x/codecs/vp8.h
    host1x/codecs/vp9.cpp
    host1x/codecs/vp9.h
    host1x/codec_types.h
    host1x/ffmpeg.cpp
    host1x/ffmpeg.h
    host1x/control.cpp
    host1x/control.h
    host1x/gpu_device_memory_manager.cpp
    host1x/gpu_device_memory_manager.h
    host1x/host1x.cpp
    host1x/host1x.h
    host1x/nvdec.cpp
    host1x/nvdec.h
    host1x/nvdec_common.h
    host1x/syncpoint_manager.cpp
    host1x/syncpoint_manager.h
    host1x/vic.cpp
    host1x/vic.h
    macro.cpp
    macro.h
    macro_turing.h
    macro_turing_jit.h
    fence_manager.h
    gpu.cpp
    gpu.h
    native_root_table.h
    native_semaphore.h
    back_thread_stats.cpp
    back_thread_stats.h
    sync_counters.cpp
    page_interest.h
    sync_counters.h
    gpu_split.cpp
    frame_snapshot.h
    upload_stats.h
    gpu_split.h
    gpu_written_pages.h
    gpu_thread.cpp
    gpu_thread.h
    guest_memory.h
    invalidation_accumulator.h
    memory_manager.cpp
    memory_manager.h
    present.h
    pte_kind.h
    query_cache/bank_base.h
    query_cache/pending_reports.h
    query_cache/report_read_wait.h
    query_cache/query_base.h
    query_cache/query_cache_base.h
    query_cache/query_cache.h
    query_cache/query_stream.h
    query_cache/types.h
    query_cache.h
    rasterizer_interface.h
    renderer_base.cpp
    renderer_base.h

    # Null
    renderer_null/null_rasterizer.cpp
    renderer_null/null_rasterizer.h
    renderer_null/renderer_null.cpp
    renderer_null/renderer_null.h

    # Vulkan
    renderer_vulkan/present/anti_alias_pass.h
    renderer_vulkan/present/filters.cpp
    renderer_vulkan/present/filters.h
    renderer_vulkan/present/fsr.cpp
    renderer_vulkan/present/fsr.h
    renderer_vulkan/present/fxaa.cpp
    renderer_vulkan/present/fxaa.h
    renderer_vulkan/present/layer.cpp
    renderer_vulkan/present/layer.h
    renderer_vulkan/present/present_push_constants.h
    renderer_vulkan/present/smaa.cpp
    renderer_vulkan/present/smaa.h
    renderer_vulkan/present/sgsr.cpp
    renderer_vulkan/present/sgsr.h
    renderer_vulkan/present/util.cpp
    renderer_vulkan/present/util.h
    renderer_vulkan/present/window_adapt_pass.cpp
    renderer_vulkan/present/window_adapt_pass.h
    renderer_vulkan/blit_image.cpp
    renderer_vulkan/blit_image.h
    renderer_vulkan/fixed_pipeline_state.cpp
    renderer_vulkan/fixed_pipeline_state.h
    renderer_vulkan/maxwell_to_vk.cpp
    renderer_vulkan/maxwell_to_vk.h
    renderer_vulkan/pipeline_helper.h
    renderer_vulkan/pipeline_statistics.cpp
    renderer_vulkan/pipeline_statistics.h
    renderer_vulkan/renderer_vulkan.h
    renderer_vulkan/renderer_vulkan.cpp
    renderer_vulkan/vk_blit_screen.cpp
    renderer_vulkan/vk_blit_screen.h
    renderer_vulkan/vk_buffer_cache_base.cpp
    renderer_vulkan/vk_buffer_cache.cpp
    renderer_vulkan/vk_buffer_cache.h
    renderer_vulkan/vk_command_pool.cpp
    renderer_vulkan/vk_command_pool.h
    renderer_vulkan/vk_compute_pass.cpp
    renderer_vulkan/vk_compute_pass.h
    renderer_vulkan/vk_compute_pipeline.cpp
    renderer_vulkan/vk_compute_pipeline.h
    renderer_vulkan/vk_descriptor_buffer.cpp
    renderer_vulkan/vk_descriptor_buffer.h
    renderer_vulkan/vk_descriptor_pool.cpp
    renderer_vulkan/vk_descriptor_pool.h
    renderer_vulkan/vk_fence_manager.cpp
    renderer_vulkan/vk_fence_manager.h
    renderer_vulkan/vk_graphics_pipeline.cpp
    renderer_vulkan/vk_graphics_pipeline.h
    renderer_vulkan/vk_multi_range_buffer.cpp
    renderer_vulkan/vk_multi_range_buffer.h
    renderer_vulkan/vk_master_semaphore.cpp
    renderer_vulkan/vk_master_semaphore.h
    renderer_vulkan/vk_pipeline_cache.cpp
    renderer_vulkan/vk_pipeline_cache.h
    renderer_vulkan/vk_present_manager.cpp
    renderer_vulkan/vk_present_manager.h
    renderer_vulkan/vk_query_cache.cpp
    renderer_vulkan/vk_query_cache.h
    renderer_vulkan/vk_frame_dump.cpp
    renderer_vulkan/vk_frame_dump.h
    renderer_vulkan/vk_rasterizer.cpp
    renderer_vulkan/vk_rasterizer.h
    renderer_vulkan/vk_render_pass_cache.cpp
    renderer_vulkan/vk_render_pass_cache.h
    renderer_vulkan/vk_resource_pool.cpp
    renderer_vulkan/vk_resource_pool.h
    renderer_vulkan/vk_scheduler.cpp
    renderer_vulkan/vk_scheduler.h
    renderer_vulkan/vk_shader_reuse.cpp
    renderer_vulkan/vk_shader_reuse.h
    renderer_vulkan/vk_shader_util.cpp
    renderer_vulkan/vk_shader_util.h
    renderer_vulkan/vk_staging_buffer_pool.cpp
    renderer_vulkan/vk_staging_buffer_pool.h
    renderer_vulkan/vk_state_tracker.cpp
    renderer_vulkan/vk_state_tracker.h
    renderer_vulkan/vk_swapchain.cpp
    renderer_vulkan/vk_swapchain.h
    renderer_vulkan/vk_fsr3_upscaler.cpp
    renderer_vulkan/vk_fsr3_upscaler.h
    renderer_vulkan/vk_fsr4_upscaler.cpp
    renderer_vulkan/vk_fsr4_upscaler.h
    renderer_vulkan/vk_texture_cache.cpp
    renderer_vulkan/vk_texture_cache.h
    renderer_vulkan/vk_texture_cache_base.cpp
    renderer_vulkan/vk_turbo_mode.cpp
    renderer_vulkan/vk_turbo_mode.h
    renderer_vulkan/vk_update_descriptor.cpp
    renderer_vulkan/vk_update_descriptor.h
    vulkan_common/vulkan_debug_callback.cpp
    vulkan_common/vulkan_debug_callback.h
    vulkan_common/vulkan_device.cpp
    vulkan_common/vulkan_device.h
    vulkan_common/vulkan_instance.cpp
    vulkan_common/vulkan_instance.h
    vulkan_common/vulkan_library.cpp
    vulkan_common/vulkan_library.h
    vulkan_common/vulkan_memory_allocator.cpp
    vulkan_common/vulkan_memory_allocator.h
    vulkan_common/vulkan_surface.cpp
    vulkan_common/vulkan_surface.h
    vulkan_common/vulkan_wrapper.cpp
    vulkan_common/vulkan_wrapper.h
    vulkan_common/nsight_aftermath_tracker.cpp
    vulkan_common/nsight_aftermath_tracker.h
    vulkan_common/vma.h
    vulkan_common/vulkan.h

    shader_cache.cpp
    shader_cache.h
    shader_environment.cpp
    shader_environment.h
    shader_notify.cpp
    shader_notify.h
    smaa_area_tex.h
    smaa_search_tex.h
    surface.cpp
    surface.h
    texture_cache/accelerated_swizzle.cpp
    texture_cache/accelerated_swizzle.h
    texture_cache/decode_bc.cpp
    texture_cache/decode_bc.h
    texture_cache/compact_texture_table.h
    texture_cache/texture_bank_reuse.h
    texture_cache/descriptor_table.h
    texture_cache/formatter.cpp
    texture_cache/formatter.h
    texture_cache/format_lookup_table.cpp
    texture_cache/format_lookup_table.h
    texture_cache/image_base.cpp
    texture_cache/image_base.h
    texture_cache/image_info.cpp
    texture_cache/big_image_trace.h
    texture_cache/image_info.h
    texture_cache/pending_download.h
    texture_cache/image_view_base.cpp
    texture_cache/image_view_base.h
    texture_cache/image_view_info.cpp
    texture_cache/image_view_info.h
    texture_cache/lookup_memo.h
    texture_cache/render_targets.h
    texture_cache/samples_helper.h
    texture_cache/texture_cache.cpp
    texture_cache/texture_cache.h
    texture_cache/texture_cache_base.h
    texture_cache/texture_cache_stats.h
    texture_cache/types.h
    texture_cache/util.cpp
    texture_cache/util.h
    textures/astc.h
    textures/astc.cpp
    textures/bcn.cpp
    textures/bcn.h
    textures/decoders.cpp
    textures/decoders.h
    textures/texture.cpp
    textures/texture.h
    textures/workers.cpp
    textures/workers.h
    transform_feedback.cpp
    transform_feedback.h
    video_core.cpp
    video_core.h
)

if (ENABLE_LSFG)
    target_sources(video_core PRIVATE
        frame_gen/lossless_dll.cpp
        frame_gen/lossless_dll.h
        frame_gen/lsfg_translate.cpp
        frame_gen/lsfg_translate.h
        renderer_vulkan/present/frame_gen.cpp
        renderer_vulkan/present/frame_gen.h
        renderer_vulkan/present/frame_gen_pacer.cpp
        renderer_vulkan/present/frame_gen_pacer.h
        renderer_vulkan/present/lsfg_alpha.cpp
        renderer_vulkan/present/lsfg_alpha.h
        renderer_vulkan/present/lsfg_beta.cpp
        renderer_vulkan/present/lsfg_beta.h
        renderer_vulkan/present/lsfg_chain.cpp
        renderer_vulkan/present/lsfg_chain.h
        renderer_vulkan/present/lsfg_common.cpp
        renderer_vulkan/present/lsfg_common.h
        renderer_vulkan/present/lsfg_delta.cpp
        renderer_vulkan/present/lsfg_delta.h
        renderer_vulkan/present/lsfg_gamma.cpp
        renderer_vulkan/present/lsfg_gamma.h
        renderer_vulkan/present/lsfg_generate.cpp
        renderer_vulkan/present/lsfg_generate.h
        renderer_vulkan/present/lsfg_mipmaps.cpp
        renderer_vulkan/present/lsfg_mipmaps.h
        renderer_vulkan/present/lsfg_shaders.cpp
        renderer_vulkan/present/lsfg_shaders.h
    )
    target_compile_definitions(video_core PUBLIC HAS_LSFG)
endif()

if (ENABLE_RESHADE)
    set(BUNDLED_FX_DIR ${CMAKE_SOURCE_DIR}/dist/post_shaders)
    set(BUNDLED_FX_HEADER ${CMAKE_CURRENT_BINARY_DIR}/bundled_fx_effects.h)
    file(GLOB BUNDLED_FX_FILES ${BUNDLED_FX_DIR}/*.fx)

    add_custom_command(
        OUTPUT ${BUNDLED_FX_HEADER}
        COMMAND ${CMAKE_COMMAND} -P
            ${CMAKE_CURRENT_SOURCE_DIR}/post_processing/GenerateBundledEffects.cmake
            ${BUNDLED_FX_DIR} ${BUNDLED_FX_HEADER}
        DEPENDS ${BUNDLED_FX_FILES}
    )

    set(BUNDLED_PRESET_DIR ${CMAKE_SOURCE_DIR}/dist/post_presets)
    set(BUNDLED_PRESET_HEADER ${CMAKE_CURRENT_BINARY_DIR}/bundled_fx_presets.h)
    file(GLOB BUNDLED_PRESET_FILES ${BUNDLED_PRESET_DIR}/*.fxp)

    add_custom_command(
        OUTPUT ${BUNDLED_PRESET_HEADER}
        COMMAND ${CMAKE_COMMAND} -P
            ${CMAKE_CURRENT_SOURCE_DIR}/post_processing/GenerateBundledPresets.cmake
            ${BUNDLED_PRESET_DIR} ${BUNDLED_PRESET_HEADER}
        DEPENDS ${BUNDLED_PRESET_FILES}
    )

    target_sources(video_core PRIVATE
        post_processing/fx_chain.cpp
        post_processing/fx_chain.h
        post_processing/fx_compile.cpp
        post_processing/fx_compile.h
        post_processing/fx_effect.cpp
        post_processing/fx_effect.h
        post_processing/fx_preset.cpp
        post_processing/fx_preset.h
        renderer_vulkan/present/post_process.cpp
        renderer_vulkan/present/post_process.h
        ${BUNDLED_FX_HEADER}
        ${BUNDLED_PRESET_HEADER}
    )
    target_include_directories(video_core PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(video_core PRIVATE reshadefx::reshadefx)
    target_compile_definitions(video_core PUBLIC HAS_RESHADE)
endif()

if (ENABLE_OPENGL)
    target_sources(video_core PRIVATE
        renderer_opengl/present/filters.cpp
        renderer_opengl/present/filters.h
        renderer_opengl/present/fsr.cpp
        renderer_opengl/present/fsr.h
        renderer_opengl/present/fxaa.cpp
        renderer_opengl/present/fxaa.h
        renderer_opengl/present/layer.cpp
        renderer_opengl/present/layer.h
        renderer_opengl/present/present_uniforms.h
        renderer_opengl/present/smaa.cpp
        renderer_opengl/present/smaa.h
        renderer_opengl/present/util.h
        renderer_opengl/present/window_adapt_pass.cpp
        renderer_opengl/present/window_adapt_pass.h
        renderer_opengl/blit_image.cpp
        renderer_opengl/blit_image.h
        renderer_opengl/gl_blit_screen.cpp
        renderer_opengl/gl_blit_screen.h
        renderer_opengl/gl_buffer_cache_base.cpp
        renderer_opengl/gl_buffer_cache.cpp
        renderer_opengl/gl_buffer_cache.h
        renderer_opengl/gl_compute_pipeline.cpp
        renderer_opengl/gl_compute_pipeline.h
        renderer_opengl/gl_device.cpp
        renderer_opengl/gl_device.h
        renderer_opengl/gl_fence_manager.cpp
        renderer_opengl/gl_fence_manager.h
        renderer_opengl/gl_graphics_pipeline.cpp
        renderer_opengl/gl_graphics_pipeline.h
        renderer_opengl/gl_rasterizer.cpp
        renderer_opengl/gl_rasterizer.h
        renderer_opengl/gl_resource_manager.cpp
        renderer_opengl/gl_resource_manager.h
        renderer_opengl/gl_shader_cache.cpp
        renderer_opengl/gl_shader_cache.h
        renderer_opengl/gl_shader_manager.cpp
        renderer_opengl/gl_shader_manager.h
        renderer_opengl/gl_shader_context.h
        renderer_opengl/gl_shader_util.cpp
        renderer_opengl/gl_shader_util.h
        renderer_opengl/gl_state_tracker.cpp
        renderer_opengl/gl_state_tracker.h
        renderer_opengl/gl_staging_buffer_pool.cpp
        renderer_opengl/gl_staging_buffer_pool.h
        renderer_opengl/gl_texture_cache.cpp
        renderer_opengl/gl_texture_cache.h
        renderer_opengl/gl_texture_cache_base.cpp
        renderer_opengl/gl_query_cache.cpp
        renderer_opengl/gl_query_cache.h
        renderer_opengl/maxwell_to_gl.h
        renderer_opengl/renderer_opengl.cpp
        renderer_opengl/renderer_opengl.h
        renderer_opengl/util_shaders.cpp
        renderer_opengl/util_shaders.h
    )
endif()

target_link_libraries(video_core PUBLIC common core)
target_link_libraries(video_core PRIVATE nlohmann_json::nlohmann_json)
target_link_libraries(video_core PUBLIC shader_recompiler stb bc_decoder gpu_logging)
if (ENABLE_OPENGL)
    target_link_libraries(video_core PUBLIC glad)
endif()

if (YUZU_USE_EXTERNAL_FFMPEG)
    add_dependencies(video_core ffmpeg-build)
endif()

target_include_directories(video_core PUBLIC ${FFmpeg_INCLUDE_DIR})

target_link_libraries(video_core PRIVATE ${FFmpeg_LIBRARIES})
target_link_options(video_core PRIVATE ${FFmpeg_LDFLAGS})

add_dependencies(video_core host_shaders)
target_include_directories(video_core PRIVATE ${HOST_SHADERS_INCLUDE})

target_link_libraries(video_core PRIVATE sirit::sirit)

# Header-only stuff needed by all dependent targets
target_link_libraries(video_core PUBLIC Vulkan::Headers Vulkan::UtilityHeaders GPUOpen::VulkanMemoryAllocator)

if (ENABLE_NSIGHT_AFTERMATH)
    if (NOT DEFINED ENV{NSIGHT_AFTERMATH_SDK})
        message(FATAL_ERROR "Environment variable NSIGHT_AFTERMATH_SDK has to be provided")
    endif()
    if (NOT WIN32)
        message(FATAL_ERROR "Nsight Aftermath doesn't support non-Windows platforms")
    endif()
    target_compile_definitions(video_core PRIVATE HAS_NSIGHT_AFTERMATH)
    target_include_directories(video_core PRIVATE "$ENV{NSIGHT_AFTERMATH_SDK}/include")
endif()

# EDEN_PROFILE_SYMBOLS: embed full debug info in video_core objects of optimized builds, so CPU
# profilers name its internal functions instead of the nearest public symbol. Code generation is
# unchanged.
option(EDEN_PROFILE_SYMBOLS "Embed full debug info in video_core for profiling" OFF)
if (MSVC AND EDEN_PROFILE_SYMBOLS)
    set_property(TARGET video_core PROPERTY MSVC_DEBUG_INFORMATION_FORMAT Embedded)
endif()

if (MSVC)
    target_compile_options(video_core PRIVATE
        /we4242 # 'identifier': conversion from 'type1' to 'type2', possible loss of data
        /we4244 # 'conversion': conversion from 'type1' to 'type2', possible loss of data
    )
else()
    if (APPLE)
        # error: declaration shadows a typedef in 'interval_base_set<SubType, DomainT, Compare, Interval, Alloc>'
        # error: implicit conversion loses integer precision: 'int' to 'boost::icl::bound_type' (aka 'unsigned char')
        target_compile_options(video_core PRIVATE
            $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-shadow>
            $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-local-typedef>)
    else()
        target_compile_options(video_core PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:-Wconversion>)
    endif()

    target_compile_options(video_core PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-sign-conversion>)

    # xbyak
    set_source_files_properties(macro/macro_jit_x64.cpp PROPERTIES COMPILE_OPTIONS "-Wno-conversion;-Wno-shadow")

    # Get around GCC failing with intrinsics in Debug
    if (CXX_GCC AND CMAKE_BUILD_TYPE MATCHES "Debug")
        set_source_files_properties(host1x/vic.cpp PROPERTIES COMPILE_OPTIONS "-O2")
    endif()
endif()

if (ENABLE_OPENGL)
    target_compile_definitions(video_core PUBLIC HAS_OPENGL)
endif()

if (ARCHITECTURE_x86_64)
    target_link_libraries(video_core PUBLIC xbyak::xbyak)
endif()

if (ARCHITECTURE_x86_64 OR ARCHITECTURE_arm64)
    target_link_libraries(video_core PRIVATE dynarmic::dynarmic)
endif()

if (ANDROID AND ARCHITECTURE_arm64)
    target_link_libraries(video_core PRIVATE adrenotools)
endif()

# NVIDIA DLSS through NVIDIA Streamline, in place of a game's own DLSS when the setting is on
# (ported from Eglantine, by Duck912). Only Streamline's MIT-licensed headers are compiled in and
# nothing of NVIDIA's is linked or copied: sl.interposer.dll and the DLSS plugins are loaded at run
# time from the user's PC.
cmake_dependent_option(ENABLE_NVIDIA_DLSS "Enable NVIDIA DLSS through NVIDIA Streamline" ON
                       "MSVC AND ARCHITECTURE_x86_64" OFF)
set(EGLANTINE_STREAMLINE_SDK "" CACHE PATH
    "NVIDIA Streamline SDK directory for its headers (empty: download them)")
if (ENABLE_NVIDIA_DLSS)
    if (EGLANTINE_STREAMLINE_SDK)
        set(STREAMLINE_INCLUDE_DIR "${EGLANTINE_STREAMLINE_SDK}/include")
    else()
        AddJsonPackage(NAME streamline DOWNLOAD_ONLY)
        set(STREAMLINE_INCLUDE_DIR "${streamline_SOURCE_DIR}/include")
    endif()
    target_sources(video_core PRIVATE
        renderer_vulkan/vk_streamline_dlss.cpp
        renderer_vulkan/vk_streamline_dlss.h
        vulkan_common/streamline.cpp
        vulkan_common/streamline.h
        vulkan_common/streamline_api.h
    )
    target_include_directories(video_core PRIVATE "${STREAMLINE_INCLUDE_DIR}")
    target_link_libraries(video_core PRIVATE version wintrust crypt32)
    target_compile_definitions(video_core PUBLIC EGLANTINE_STREAMLINE)
    message(STATUS "NVIDIA DLSS through Streamline: ${STREAMLINE_INCLUDE_DIR}")
endif()

# NVN-HLE on D3D12, skeleton. Compiled in on Windows/MSVC but inert:
# it is chosen only when the NVN-HLE renderer is D3D12 (setting nvn_renderer, or
# EDEN_NVN_RENDERER=d3d12) while NVN-HLE is on (video_core.cpp). The yuzu frontend shows the
# setting only in builds with it (src/yuzu/CMakeLists.txt).
cmake_dependent_option(ENABLE_D3D12_NVN "NVN-HLE D3D12 sink (Windows only, experimental)" ON
                       "WIN32 AND MSVC" OFF)
if (ENABLE_D3D12_NVN)
    target_sources(video_core PRIVATE
        renderer_d3d12/d3d12_device.cpp
        renderer_d3d12/d3d12_device.h
        renderer_d3d12/d3d12_swapchain.cpp
        renderer_d3d12/d3d12_swapchain.h
        renderer_d3d12/nvn/d3d12_nvn_context.cpp
        renderer_d3d12/nvn/d3d12_nvn_context.h
        renderer_d3d12/renderer_d3d12.cpp
        renderer_d3d12/renderer_d3d12.h
    )
    # No import libraries: d3d12.dll and dxgi.dll are loaded at run time (d3d12_device.cpp), so a
    # process that does not choose this renderer never loads them.
    target_compile_definitions(video_core PRIVATE HAS_D3D12_NVN)
endif()

# AMD FSR 4 in place of a game's own DLSS evaluation (setting upscaler = Fsr4). The upscaler is the
# fsr4-vk provider (externals/fsr4-vk), loaded at run time from amd_fidelityfx_upscaler_vk.dll
# (.so on Linux): nothing of it is linked, only its FidelityFX API headers (MIT) are compiled in.
set(FSR4_VK_API_DIR "${PROJECT_SOURCE_DIR}/externals/fsr4-vk/third_party/fidelityfx-api")
target_include_directories(video_core PRIVATE
    "${FSR4_VK_API_DIR}/upscalers/include"
    "${FSR4_VK_API_DIR}/api/include")
if (NOT WIN32)
    target_link_libraries(video_core PRIVATE ${CMAKE_DL_LIBS})
endif()

create_target_directory_groups(video_core)

# nvn-hle (NVN high-level emulation, from Eglantine fef8f49)
target_sources(video_core PRIVATE
    nvn/guest_layouts.h
    nvn/guest_memory.h
    nvn/nvn_enums.inc
    nvn/nvn_functions.inc
    nvn/nvn_signatures.inc
    nvn/nvn_types.h
    nvn/package_host_fs.cpp
    nvn/package_host_fs.h
    nvn/package_shaders.cpp
    nvn/package_shaders.h
    nvn/prerec_probe.cpp
    nvn/prerec_probe.h
    nvn/queue_sync.cpp
    nvn/queue_sync.h
    nvn/record_ahead_gate.h
    nvn/record.h
    nvn/recorder.cpp
    nvn/recorder.h
    nvn/recorder_commands.cpp
    nvn/recorder_impl.h
    nvn/shader/nvn_driver_layout.h
    nvn/sink.h
    nvn/sink_gate.cpp
    nvn/sink_gate.h
    nvn/state_layouts.h
    nvn/timestamp_mode.cpp
    nvn/timestamp_mode.h
    nvn/upscaler_status.h
    nvn/uniform_snapshot.cpp
    nvn/uniform_snapshot.h
    renderer_vulkan/nvn/nvn_texture_layout.cpp
    renderer_vulkan/nvn/nvn_texture_layout.h
)

# nvn-hle: the Vulkan sink and what it needs
target_sources(video_core PRIVATE
    buffer_cache/raw_coverage.h
    buffer_cache/raw_global_table.h
    game_frame_size.h
    load_progress.h
    native_tensor_programs.h
    nvn/shader/nvn_compute_bank.cpp
    nvn/shader/nvn_compute_bank.h
    nvn/shader/nvn_descriptor_layout.cpp
    nvn/shader/nvn_descriptor_layout.h
    nvn/shader/nvn_handle_program.h
    nvn/shader/nvn_program_map.cpp
    nvn/shader/nvn_program_map.h
    nvn_draw_probe.cpp
    nvn_draw_probe.h
    nx2.h
    pathdiff.cpp
    pathdiff.h
    pipeline_cache_files.h
    renderer_vulkan/nvn/nvn_alias_gpu.cpp
    renderer_vulkan/nvn/nvn_alias_gpu.h
    renderer_vulkan/nvn/nvn_astc_gpu.cpp
    renderer_vulkan/nvn/nvn_astc_gpu.h
    renderer_vulkan/nvn/nvn_backing_log.h
    renderer_vulkan/nvn/nvn_barrier.h
    renderer_vulkan/nvn/nvn_barrier_track.h
    renderer_vulkan/nvn/nvn_bc_encode.cpp
    renderer_vulkan/nvn/nvn_bc_encode.h
    renderer_vulkan/nvn/nvn_compute.cpp
    renderer_vulkan/nvn/nvn_condition_prefetch.h
    renderer_vulkan/nvn/nvn_context.cpp
    renderer_vulkan/nvn/nvn_context.h
    renderer_vulkan/nvn/nvn_costsplit.cpp
    renderer_vulkan/nvn/nvn_costsplit.h
    renderer_vulkan/nvn/nvn_counters.cpp
    renderer_vulkan/nvn/nvn_counters.h
    renderer_vulkan/nvn/nvn_debug.cpp
    renderer_vulkan/nvn/nvn_debug.h
    renderer_vulkan/nvn/nvn_diag_textures.cpp
    renderer_vulkan/nvn/nvn_diag_textures.h
    renderer_vulkan/nvn/nvn_dlss.cpp
    renderer_vulkan/nvn/nvn_dlss.h
    renderer_vulkan/nvn/nvn_fsr3.cpp
    renderer_vulkan/nvn/nvn_fsr3.h
    renderer_vulkan/nvn/nvn_fsr3_fi.cpp
    renderer_vulkan/nvn/nvn_fsr3_fi.h
    renderer_vulkan/nvn/nvn_draw.cpp
    renderer_vulkan/nvn/nvn_draw.h
    renderer_vulkan/nvn/nvn_draw_clear.cpp
    renderer_vulkan/nvn/nvn_draw_debug.cpp
    renderer_vulkan/nvn/nvn_draw_descriptors.cpp
    renderer_vulkan/nvn/nvn_draw_indirect.cpp
    renderer_vulkan/nvn/nvn_draw_log.cpp
    renderer_vulkan/nvn/nvn_draw_mesh.cpp
    renderer_vulkan/nvn/nvn_draw_plan.h
    renderer_vulkan/nvn/nvn_draw_probe.cpp
    renderer_vulkan/nvn/nvn_draw_resources.cpp
    renderer_vulkan/nvn/nvn_draw_resources.h
    renderer_vulkan/nvn/nvn_draw_shadow.cpp
    renderer_vulkan/nvn/nvn_exec.cpp
    renderer_vulkan/nvn/nvn_features.h
    renderer_vulkan/nvn/nvn_format.cpp
    renderer_vulkan/nvn/nvn_format.h
    renderer_vulkan/nvn/nvn_frame_gen.cpp
    renderer_vulkan/nvn/nvn_frame_gen.h
    renderer_vulkan/nvn/nvn_gpu_profile.cpp
    renderer_vulkan/nvn/nvn_gpu_profile.h
    renderer_vulkan/nvn/nvn_gpu_writes.h
    renderer_vulkan/nvn/nvn_host_import.cpp
    renderer_vulkan/nvn/nvn_host_import.h
    renderer_vulkan/nvn/nvn_impl.h
    renderer_vulkan/nvn/nvn_line_guard.cpp
    renderer_vulkan/nvn/nvn_line_guard.h
    renderer_vulkan/nvn/nvn_mesh_indirect.cpp
    renderer_vulkan/nvn/nvn_mesh_indirect.h
    renderer_vulkan/nvn/nvn_pass_state.h
    renderer_vulkan/nvn/nvn_pathdiff.cpp
    renderer_vulkan/nvn/nvn_pipeline_cache.cpp
    renderer_vulkan/nvn/nvn_pipeline_cache.h
    renderer_vulkan/nvn/nvn_pipeline_cache_disk.cpp
    renderer_vulkan/nvn/nvn_pipeline_disk.cpp
    renderer_vulkan/nvn/nvn_pipeline_disk.h
    renderer_vulkan/nvn/nvn_pipeline_gpl.cpp
    renderer_vulkan/nvn/nvn_pipeline_impl.h
    renderer_vulkan/nvn/nvn_pipeline_log.cpp
    renderer_vulkan/nvn/nvn_pipeline_state.cpp
    renderer_vulkan/nvn/nvn_pipeline_state.h
    renderer_vulkan/nvn/nvn_pipeline_vk.cpp
    renderer_vulkan/nvn/nvn_pool_mirror.cpp
    renderer_vulkan/nvn/nvn_pool_mirror.h
    renderer_vulkan/nvn/nvn_record_ahead.cpp
    renderer_vulkan/nvn/nvn_record_ahead.h
    renderer_vulkan/nvn/nvn_ra_vram.h
    renderer_vulkan/nvn/nvn_ra_validate.h
    renderer_vulkan/nvn/nvn_mirror_raw_stats.cpp
    renderer_vulkan/nvn/nvn_mirror_raw_stats.h
    renderer_vulkan/nvn/nvn_mirror_memo.h
    renderer_vulkan/nvn/nvn_mirror_prehash.cpp
    renderer_vulkan/nvn/nvn_mirror_prehash.h
    renderer_vulkan/nvn/nvn_tex_prehash.cpp
    renderer_vulkan/nvn/nvn_tex_prehash.h
    renderer_vulkan/nvn/nvn_replay_phases.cpp
    renderer_vulkan/nvn/nvn_replay_phases.h
    renderer_vulkan/nvn/nvn_rescale.cpp
    renderer_vulkan/nvn/nvn_rescale.h
    renderer_vulkan/nvn/nvn_resources.cpp
    renderer_vulkan/nvn/nvn_sampler_aniso.h
    renderer_vulkan/nvn/nvn_screenshot.cpp
    renderer_vulkan/nvn/nvn_screenshot.h
    renderer_vulkan/nvn/nvn_settings_notice.h
    renderer_vulkan/nvn/nvn_sparse.cpp
    renderer_vulkan/nvn/nvn_sparse.h
    renderer_vulkan/nvn/nvn_sparse_layout.cpp
    renderer_vulkan/nvn/nvn_sparse_layout.h
    renderer_vulkan/nvn/nvn_storage.cpp
    renderer_vulkan/nvn/nvn_submit_policy.h
    renderer_vulkan/nvn/nvn_temporal.cpp
    renderer_vulkan/nvn/nvn_temporal.h
    renderer_vulkan/nvn/nvn_uniform_snapshot.cpp
    renderer_vulkan/nvn/nvn_uniform_snapshot.h
    renderer_vulkan/nvn/nvn_untile_gpu.cpp
    renderer_vulkan/nvn/nvn_untile_gpu.h
    renderer_vulkan/nvn/nvn_upload.cpp
    renderer_vulkan/nvn/nvn_upload.h
    renderer_vulkan/nvn/nvn_upscale.cpp
    renderer_vulkan/nvn/nvn_vertex_stage.h
    renderer_vulkan/nvn/nvn_vertex_stage_gpu.cpp
    renderer_vulkan/nvn/nvn_vertex_stage_gpu.h
    renderer_vulkan/nvn/nvn_viewport.h
    renderer_vulkan/nvn/nvn_vtxcov.cpp
    renderer_vulkan/nvn/nvn_vtxcov.h
    renderer_vulkan/nvn/nvn_write_back.cpp
    renderer_vulkan/nvn/nvn_write_back.h
    renderer_vulkan/present/fsr3.cpp
    renderer_vulkan/present/fsr3.h
    renderer_vulkan/present/present_semaphore_ticks.h
    renderer_vulkan/vk_pipeline_library.cpp
    renderer_vulkan/vk_pipeline_library.h
    renderer_vulkan/vk_raw_coverage.cpp
    renderer_vulkan/vk_raw_coverage.h
    renderer_vulkan/vk_viewport_scale.h
    sampler_overrides.h
    shader_log.cpp
    shader_log.h
    shader_log_title.h
    upscaler.cpp
    upscaler.h
    vulkan_common/cooperative_matrix.h
)

# nvn-hle: identity of the shader translation sources (CMakeModules/GenerateTranslationEpoch.cmake).
# nvn-hle's pipeline disk cache stores SPIR-V and is keyed by it, so an edit of the recompiler or
# of the native Ampere front end never serves stale SPIR-V. Recomputed at every build; the
# generated file only changes when a translation input did.
set(NVN_TRANSLATION_EPOCH_SOURCE ${CMAKE_CURRENT_BINARY_DIR}/nvn_translation_epoch.cpp)
add_custom_target(nvn_translation_epoch
    BYPRODUCTS ${NVN_TRANSLATION_EPOCH_SOURCE}
    COMMAND ${CMAKE_COMMAND}
        -DSOURCE_DIR=${PROJECT_SOURCE_DIR}
        -DOUTPUT=${NVN_TRANSLATION_EPOCH_SOURCE}
        -P ${PROJECT_SOURCE_DIR}/CMakeModules/GenerateTranslationEpoch.cmake
    COMMENT "Hashing the shader translation sources"
    VERBATIM
)
target_sources(video_core PRIVATE ${NVN_TRANSLATION_EPOCH_SOURCE})
add_dependencies(video_core nvn_translation_epoch)
