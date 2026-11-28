// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 n2den Contributors
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

#include <vector>
#include <string>
#include <mutex>
#include <map>
#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <atomic>
#include <chrono>

#include <fmt/format.h>

#include "common/boot_counter.h"
#include "common/frame_stats.h"
#include "common/logging.h"
#include "common/tl_ring.h"
#include "core/core.h"
#include "core/hle/nvn/hle_call.h"
#include "core/hle/nvn/hle_runtime.h"
#include "video_core/nvn/prerec_probe.h"

// Sync family: NVNsync. `nvnQueueFenceSync` and `nvnQueueWaitSync` live in functions_queue.cpp (the
// Recorder fences the sync with the sequence number of the submission).
namespace Core::NvnHle::Hle {
namespace {

// NVNsyncWaitResult.
constexpr u32 SyncAlreadySignaled = 0;
constexpr u32 SyncConditionSatisfied = 1;
constexpr u32 SyncTimeoutExpired = 2;
constexpr u32 SyncFailed = 3;

/// NVN's "wait forever" is ~0ULL; anything beyond a year is treated as infinite as well (and keeps
/// the deadline arithmetic of the waits away from overflow).
constexpr u64 InfiniteTimeoutNs = u64{365} * 24 * 3600 * 1'000'000'000ULL;

void nvnSyncInitialize(Call& c) {
    const u64 sync = c.args.NextPointer();
    static_cast<void>(c.args.NextPointer()); // device
    c.ret.SetBool(c.rec.SyncInitialize(sync));
}

void nvnSyncFinalize(Call& c) {
    c.rec.SyncFinalize(c.args.NextPointer());
}

void nvnSyncSetDebugLabel(Call& c) {
    static_cast<void>(c);
}

/// BLOCKING. SDK (3.2.0 sdk+0x5ec180, 1.0.0 sdk+0x5c8300), in this order: a sync that was only
/// initialized (nothing fenced or signalled it) FAILS; a signalled sync (a completed fence, or the
/// sync nvnWindowAcquireTexture hands back, Recorder::SyncSetSignaled) is ALREADY_SIGNALED,
/// whatever the timeout; otherwise the wait runs to a deadline of timeout / 1000 microseconds
/// (~0 waits forever), so a timeout below 1000 ns polls once and expires at once, and a fence
/// that completes before the deadline is CONDITION_SATISFIED.
///
/// A fenced sync is signaled once the GPU completed the submission that carried the fence. A
/// waiting guest thread sleeps in the kernel until the Recorder's completion callback wakes it
/// (Runtime::WakeWaiters), so the physical core keeps running other guest threads meanwhile.
#ifdef _WIN32
extern "C" __declspec(dllimport) unsigned long __stdcall GetEnvironmentVariableA(const char* name, char* buffer,
                                                                                unsigned long size);
#endif

/// The syncs listed in EDEN_NX2_SYNC_LAG (hex guest addresses, comma-separated), read once.
bool SyncLagged(u64 sync) {
    static const std::vector<u64> list = [] {
        std::vector<u64> out;
        char buf[512]{};
#ifdef _WIN32
        const unsigned long n = GetEnvironmentVariableA("EDEN_NX2_SYNC_LAG", buf, sizeof(buf));
        if (n == 0 || n >= sizeof(buf)) {
            return out;
        }
#else
        const char* e = std::getenv("EDEN_NX2_SYNC_LAG");
        if (e == nullptr) {
            return out;
        }
        std::snprintf(buf, sizeof(buf), "%s", e);
#endif
        for (char* p = buf; *p;) {
            char* end = nullptr;
            const u64 v = std::strtoull(p, &end, 16);
            if (end == p) {
                break;
            }
            out.push_back(v);
            p = *end == ',' ? end + 1 : end;
        }
        LOG_INFO(Core, "[nvn] EDEN_NX2_SYNC_LAG: {} sync(s) wait one fence behind", out.size());
        return out;
    }();
    return !list.empty() && std::find(list.begin(), list.end(), sync) != list.end();
}

void nvnSyncWait(Call& c) {
    const u64 sync = c.args.NextPointer();
    const u64 timeout = c.args.NextU64();
    auto state = c.rec.GetSyncState(sync);
    if (!state) {
        c.ret.SetU32(SyncFailed);
        return;
    }
    if (state->signaled) {
        c.ret.SetU32(SyncAlreadySignaled);
        return;
    }
    // EDEN_NX2_SYNC_LAG=<sync address>[,<address>...] (experiment, off): waits without a timeout on
    // these syncs take the fence before their newest one, so the game runs one frame further ahead
    // of the GPU. Kirby Air Riders waits for the frame it just submitted (no CPU/GPU overlap); its
    // overlap comes from its GPU-done watcher (a timed wait), which must see the real fence: lagged,
    // the game rewrote per-frame data the GPU still read (136 ms GPU frames, hangs, 2026-11-28).
    // Only waits without a timeout: a game's GPU-done watcher waits with one and then frees the frame's resources (Kirby's
    // frame-done job, 3 s): it must see the real fence, or the GPU can end up waiting on a value the game already reset.
    const bool lagged = timeout >= InfiniteTimeoutNs && SyncLagged(sync);
    if (state->prev_fence_seq != 0 && lagged) {
        if (c.rec.CompletedSeq() >= state->prev_fence_seq) {
            c.ret.SetU32(SyncConditionSatisfied);
            return;
        }
        state->fence_seq = state->prev_fence_seq;
    }

    if (!state->fenced) {
        c.ret.SetU32(SyncFailed);
        return;
    }
    const u64 timeout_us = timeout / 1000;
    if (timeout != ~u64{0} && timeout_us == 0) {
        c.ret.SetU32(SyncTimeoutExpired);
        return;
    }
    const std::chrono::nanoseconds wait =
        timeout >= InfiniteTimeoutNs ? std::chrono::nanoseconds{-1}
                                     : std::chrono::microseconds{static_cast<s64>(timeout_us)};
    VideoCommon::Nvn::Recorder& rec = c.rec;
    const u64 fence = state->fence_seq;
    const bool profile = Runtime::GpuProfileEnabled();
    const bool stats = Common::FrameStats::Enabled();
    const auto begin = std::chrono::steady_clock::now();
    const u64 last = (profile || stats) ? rec.LastSeq() : 0;
    const u64 completed = (profile || stats) ? rec.CompletedSeq() : 0;
    bool signaled;
    const bool timeline = Runtime::TimelineEnabled();
    if (timeline) {
        Runtime::TimelineNote("guest_wait_begin", fence,
                              fmt::format("completed={}", rec.CompletedSeq()));
    }
    const bool ring = Common::TlRing::Armed();
    const u32 ring_tid = ring ? Runtime::TlRingTid(c.system) : 0;
    if (ring) [[unlikely]] {
        Common::TlRing::Note(Common::TlRing::GSyncWaitB, fence,
                             (rec.LastSeq() << 32) | (rec.CompletedSeq() & 0xFFFFFFFFull),
                             ring_tid);
    }
    const bool prerec = ring && VideoCommon::Nvn::PreRec::Active();
    if (prerec) [[unlikely]] {
        VideoCommon::Nvn::PreRec::OnSyncWaitBegin(fence, rec.CompletedSeq() < fence, ring_tid);
    }
    {
        signaled = c.WaitUntil([&rec, fence] { return rec.CompletedSeq() >= fence; }, wait);
    }
    if (ring) [[unlikely]] {
        Common::TlRing::Note(Common::TlRing::GSyncWaitE, fence, rec.CompletedSeq(), ring_tid);
    }
    if (prerec) [[unlikely]] {
        VideoCommon::Nvn::PreRec::OnSyncWaitEnd(fence, ring_tid);
    }
    if (timeline) {
        Runtime::TimelineNote("guest_wait_end", fence);
    }
    if (stats) {
        // Which fence the game waits for and how deep the queue is (Phase 4 diagnosis of the serial
        // CPU/GPU frame): fence == last means the game waits for everything it submitted.
        static Common::BootCounter logged;
        const auto waited_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now() - begin)
                                   .count();
        if (waited_us > 2000 && logged.Next() < 400) {
            LOG_INFO(Core,
                     "[framestats] nvnSyncWait fence {} (last submitted {}, completed {}) waited {} us, "
                     "present {}",
                     fence, last, completed, waited_us,
                     Core::g_nx2_present_count.load(std::memory_order_relaxed));
        }
    }
    if (profile) {
        c.runtime.NoteSyncWait(fence, last, completed, std::chrono::steady_clock::now() - begin);
    }
    c.ret.SetU32(signaled ? SyncConditionSatisfied : SyncTimeoutExpired);
}

/// GL interop does not exist on the console: the sync stays untouched and the calls fail as they
/// do without a GL context (nxnative does not implement them either). No prototype in nvn.h.
void nvnSyncGlInteropFails(Call& c) {
    c.ret.SetU64(0);
}

} // namespace

void RegisterSyncFunctions(Registry& registry) {
    NVN_HLE(registry, nvnSyncInitialize);
    NVN_HLE(registry, nvnSyncFinalize);
    NVN_HLE(registry, nvnSyncSetDebugLabel);
    NVN_HLE(registry, nvnSyncWait);
    registry.Add<&nvnSyncGlInteropFails>("nvnSyncInitializeFromFencedGLSync");
    registry.Add<&nvnSyncGlInteropFails>("nvnSyncCreateGLSync");
}

} // namespace Core::NvnHle::Hle
