// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <string>
#include <system_error>
#include <utility>

#include "video_core/nvn/package_host_fs.h"

namespace VideoCommon::Nvn {

namespace {

// Kirby Air Riders' pack is 16.6 GB and its shader entries sit past 16 GB: every seek must take
// 64-bit offsets.
static_assert(sizeof(std::streamoff) >= 8, "64-bit file offsets are required");

constexpr int MAX_DEPTH = 64;

std::string ToUtf8(const std::filesystem::path& path) {
    const std::u8string text = path.generic_u8string();
    return std::string(text.begin(), text.end());
}

class HostPackageFile final : public PackageFile {
public:
    HostPackageFile(std::filesystem::path path_, u64 size_) : path{std::move(path_)}, size{size_} {}

    u64 Size() const override {
        return size;
    }

    size_t ReadAt(u64 offset, std::span<u8> out) const override {
        if (offset >= size || out.empty() ||
            offset > static_cast<u64>(std::numeric_limits<std::streamoff>::max())) {
            return 0;
        }
        // Opened per read: the reader reads a few ranges per file (a head, then the file or a
        // catalogue and windows over a pack), and no handle stays open between scans.
        std::ifstream stream{path, std::ios::binary};
        if (!stream) {
            return 0;
        }
        stream.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!stream) {
            return 0;
        }
        const u64 wanted = std::min<u64>(out.size(), size - offset);
        stream.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(wanted));
        return static_cast<size_t>(stream.gcount());
    }

private:
    std::filesystem::path path;
    u64 size;
};

} // namespace

std::filesystem::path PathFromUtf8(std::string_view utf8) {
    return std::filesystem::path{
        std::u8string_view{reinterpret_cast<const char8_t*>(utf8.data()), utf8.size()}};
}

PackageFileList ListHostPackageFiles(const std::filesystem::path& root) {
    PackageFileList files;
    std::error_code ec;
    if (root.empty() || !std::filesystem::is_directory(root, ec)) {
        return files;
    }
    std::filesystem::recursive_directory_iterator it{
        root, std::filesystem::directory_options::skip_permission_denied, ec};
    const std::filesystem::recursive_directory_iterator end;
    while (!ec && it != end) {
        const std::filesystem::directory_entry& entry = *it;
        std::error_code entry_ec;
        if (entry.is_symlink(entry_ec)) {
            it.disable_recursion_pending();
        } else if (entry.is_directory(entry_ec)) {
            if (it.depth() >= MAX_DEPTH) {
                it.disable_recursion_pending();
            }
        } else if (entry.is_regular_file(entry_ec)) {
            const u64 size = entry.file_size(entry_ec);
            if (!entry_ec) {
                files.push_back({ToUtf8(entry.path().lexically_relative(root)),
                                 std::make_shared<HostPackageFile>(entry.path(), size)});
            }
        }
        it.increment(ec);
    }
    std::ranges::sort(files, {}, &PackageFileEntry::path);
    return files;
}

} // namespace VideoCommon::Nvn
