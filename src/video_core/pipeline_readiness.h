// SPDX-FileCopyrightText: Copyright 2026 n2den Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// How much the replay is held up by pipelines right now, for an embedder's first-start splash
// (embed.h GetPipelineReadiness): draws skipped because their pipeline is still building, and time
// the replay thread spends compiling a pipeline itself or waiting for another thread's compile.
// Process-wide counters (one NVN-HLE instance at a time), relaxed atomics: cheap enough for the
// slow paths that update them.

#include <atomic>
#include <chrono>

#include "common/common_types.h"

namespace VideoCore::PipelineReadiness {

/// Draws skipped because their pipeline was still building (asynchronous builds).
inline std::atomic<u64> skipped_draws{};
/// Microseconds the replay thread spent in pipeline compiles or waits (Stall scopes), cumulative.
inline std::atomic<u64> stall_us{};
/// Stall scopes in progress, and when the current run of them began (steady clock, ms).
inline std::atomic<u32> stall_active{};
inline std::atomic<s64> stall_since_ms{};
/// Stall scopes so far (compiles the replay thread did itself, and waits).
inline std::atomic<u64> stall_count{};
/// This session started with an empty shader store (the pipeline cache sets it), and the game is held at its
/// present until the first-start pipeline builds drain (embed.cpp HostAdapter::OnGuestFrame).
inline std::atomic<bool> first_start{false};
inline std::atomic<bool> holding{false};

inline s64 NowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// Around a compile or a wait on the replay thread.
struct Stall {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    Stall() {
        stall_count.fetch_add(1, std::memory_order_relaxed);
        if (stall_active.fetch_add(1, std::memory_order_relaxed) == 0) {
            stall_since_ms.store(NowMs(), std::memory_order_relaxed);
        }
    }
    ~Stall() {
        stall_us.fetch_add(static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                std::chrono::steady_clock::now() - start)
                                                .count()),
                           std::memory_order_relaxed);
        stall_active.fetch_sub(1, std::memory_order_relaxed);
    }
    Stall(const Stall&) = delete;
    Stall& operator=(const Stall&) = delete;
};

} // namespace VideoCore::PipelineReadiness
