// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <boost/container/deque.hpp>

#include "common/common_types.h"
#include "common/hdr.h"
#include "common/polyfill_thread.h"
#include "common/thread.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Core::Frontend {
class EmuWindow;
} // namespace Core::Frontend

namespace Vulkan {

class Device;
class Scheduler;
class Swapchain;

struct Frame {
    u32 width;
    u32 height;
    u32 index;
    /// Format of `image` (RecreateFrame).
    VkFormat format{VK_FORMAT_UNDEFINED};
    vk::Image image;
    vk::ImageView image_view;
    vk::ImageView storage_view;
    vk::Framebuffer framebuffer;
    vk::CommandBuffer cmdbuf;
    vk::Semaphore render_ready;
    vk::Fence present_done;
    bool storage_capable{};
    /// Encoding of the values in `image` (nvn-hle's screenshots read it; the emulated GPU path
    /// leaves it alone).
    Common::Hdr::Encoding source_encoding{Common::Hdr::Encoding::Srgb};
    /// Rendered through the renderer's Scheduler (Present) rather than submitted by another queue
    /// user (PresentSubmitted, nvn-hle): only those frames are paced by the scheduler's ticks.
    bool renderer_paced{true};
    // Set by nvn-hle's frame generation before PresentSubmitted; GetRenderFrame clears them.
    /// The swapchain copy of this frame starts no earlier than this (the real frame half a game
    /// frame after the generated one). The default: at once.
    std::chrono::steady_clock::time_point not_before{};
    /// PresentSubmitted consumes the frame without showing it (its render_ready is waited on, it
    /// goes back to the free queue): EDEN_NVN_FG_SHOW.
    bool discard{};
    /// PresentSubmitted hands this and every later frame to the "VulkanPresent" thread, started on
    /// first use when asynchronous presentation is off, so not_before does not stall the caller.
    bool via_present_thread{};
    /// A made frame (not a game frame): nvn-hle does not count it as a displayed frame
    /// (EmuWindow::OnFrameDisplayed advances TAS input once per game frame).
    bool generated{};
};

class PresentManager {
public:
    PresentManager(const vk::Instance& instance,
                   Core::Frontend::EmuWindow& render_window,
                   const Device& device,
                   MemoryAllocator& memory_allocator,
                   Scheduler& scheduler,
                   Swapchain& swapchain,
                   vk::SurfaceKHR& surface);
    ~PresentManager();

    /// Returns the last used presentation frame
    Frame* GetRenderFrame();

    /// Pushes a frame for presentation
    void Present(Frame* frame);

    /// Pushes a frame whose rendering has already been submitted to the graphics queue (signalling
    /// frame->render_ready), from a thread other than the renderer's (nvn-hle's replay). Unlike
    /// Present() it does not record through the scheduler.
    void PresentSubmitted(Frame* frame);

    /// Recreates the present frame to match the provided parameters
    void RecreateFrame(Frame* frame, u32 width, u32 height, VkFormat image_view_format,
                       VkRenderPass rd, bool storage);

    /// The same with the image's own format. `allocator` overrides the manager's (externally
    /// synchronized) allocator for the frame's image: nvn-hle's replay passes its own thread-safe
    /// one and must release the image before that allocator dies.
    void RecreateFrame(Frame* frame, u32 width, u32 height, VkFormat frame_image_format,
                       VkFormat image_view_format, VkRenderPass rd, bool storage,
                       MemoryAllocator* allocator);

    /// Gives back a frame taken with GetRenderFrame that was never presented (the caller failed
    /// before submitting any work that uses it).
    void ReturnFrame(Frame* frame);

    [[nodiscard]] bool NeedsStorage(const Frame* frame, bool required) const;

    /// Waits for the present thread to finish presenting all queued frames.
    void WaitPresent();

    /// How many additional frames can be queued without stalling the render thread
    [[nodiscard]] size_t MaxExtraFrames() const;

    /// True when frames are presented by the "VulkanPresent" thread instead of the render thread
    /// (asynchronous presentation, or a frame asked for it: Frame::via_present_thread).
    [[nodiscard]] bool UsesPresentThread() const noexcept {
        return use_present_thread || submitted_thread.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::size_t SwapchainImageCount() const { return swapchain_image_count; }
    [[nodiscard]] VkFormat SwapchainImageFormat() const { return swapchain_image_format; }
    /// Format of the frame images nvn-hle's replay draws into: the swapchain's.
    [[nodiscard]] VkFormat FrameFormat() const { return swapchain_image_format; }

private:
    void PresentThread(std::stop_token token);

    void CopyToSwapchain(Frame* frame);

    void CopyToSwapchainImpl(Frame* frame);

    void RecreateSwapchain(Frame* frame);

    void DiscardFrame(Frame* frame);

    /// Waits until frame->not_before (sleeps to about 1 ms before it, then a precise wait).
    void WaitNotBefore(const Frame* frame);

    /// The swapchain copy and present of a frame PresentSubmitted got, or its discard.
    void ShowSubmitted(Frame* frame);

    void SetImageCount();

private:
    const vk::Instance& instance;
    Core::Frontend::EmuWindow& render_window;
    const Device& device;
    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;
    Swapchain& swapchain;
    vk::SurfaceKHR& surface;
    vk::CommandPool cmdpool;
    std::vector<Frame> frames;
    boost::container::deque<Frame*> present_queue;
    boost::container::deque<Frame*> free_queue;
    std::condition_variable_any frame_cv;
    std::condition_variable free_cv;
    std::mutex swapchain_mutex;
    std::mutex queue_mutex;
    std::mutex free_mutex;
    /// Never set: its WaitFor is the precise wait of WaitNotBefore (a high resolution OS timer to
    /// shortly before the deadline on Windows, then a CPU wait). Declared before present_thread,
    /// which may wait on it until it is joined.
    Common::Event pacing_event;
    bool blit_supported;
    bool storage_supported;
    bool use_present_thread;
    /// The present thread was started for PresentSubmitted frames (Frame::via_present_thread)
    /// although use_present_thread is off; from then on every PresentSubmitted frame goes to it.
    std::atomic<bool> submitted_thread{};
    std::atomic<std::size_t> image_count{};
    std::atomic<std::size_t> swapchain_image_count{};
    std::atomic<VkFormat> swapchain_image_format{};
    // Join the worker before destroying any state used from PresentThread.
    std::jthread present_thread;
};

} // namespace Vulkan
