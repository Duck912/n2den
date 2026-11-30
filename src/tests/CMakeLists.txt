# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: 2018 yuzu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

add_executable(tests
    common/bit_field.cpp
    common/cityhash.cpp
    common/container_hash.cpp
    common/event.cpp
    common/fibers.cpp
    common/host_memory.cpp
    common/param_package.cpp
    common/range_map.cpp
    common/range_sets.cpp
    common/ring_buffer.cpp
    common/scratch_buffer.cpp
    common/undefined_fix.cpp
    common/unique_function.cpp
    core/core_timing.cpp
    core/audio_revision.cpp
    core/vfs_file_limit.cpp
    core/address_space.cpp
    core/builtin_font.cpp
    core/applet_id.cpp
    core/program_metadata.cpp
    core/native_gpu_characteristics.cpp
    core/graphics_supervisor.cpp
    core/internal_network/network.cpp
    core/jit_block_cache.cpp
    core/nvn_package_shaders.cpp
    video_core/native_semaphore.cpp
    video_core/native_shader.cpp
    video_core/n2den_debug_control.cpp
    video_core/native_census.cpp
    video_core/native_swizzle.cpp
    video_core/image_overlap.cpp
    video_core/pending_download.cpp
    video_core/memory_tracker.cpp
    video_core/astc_classify.cpp
    video_core/shader_attributes.cpp
    video_core/syncpoint_actions.cpp
    video_core/mirror_memo.cpp
    nvn/record_ahead.cpp
    input_common/calibration_configuration_job.cpp
)

create_target_directory_groups(tests)

target_link_libraries(tests PRIVATE common core input_common video_core)
if (TARGET dynarmic::dynarmic)
    target_link_libraries(tests PRIVATE dynarmic::dynarmic)  # core/jit_block_cache.cpp: the JIT cache interface
endif()
target_link_libraries(tests PRIVATE nlohmann_json::nlohmann_json)
target_link_libraries(tests PRIVATE ${PLATFORM_LIBRARIES} Catch2::Catch2WithMain Threads::Threads)

add_test(NAME tests COMMAND tests)

# needed for vma
if (NOT MSVC)
    target_compile_options(tests PRIVATE
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-conversion>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-variable>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-parameter>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-missing-field-initializers>)
endif()
