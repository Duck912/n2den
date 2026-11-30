// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <memory>
#include <string>
#include <utility>

#include "core/file_sys/vfs/vfs.h"
#include "core/hle/nvn/package_shaders.h"

namespace Core::NvnHle {

namespace {

/// A RomFS file for the package reader.
class VfsPackageFile final : public VideoCommon::Nvn::PackageFile {
public:
    explicit VfsPackageFile(FileSys::VirtualFile file_) : file{std::move(file_)} {}

    u64 Size() const override {
        return file->GetSize();
    }

    size_t ReadAt(u64 offset, std::span<u8> out) const override {
        const u64 size = file->GetSize();
        if (offset >= size || out.empty()) {
            return 0;
        }
        const size_t length = static_cast<size_t>(std::min<u64>(out.size(), size - offset));
        return file->Read(out.data(), length, static_cast<size_t>(offset));
    }

private:
    FileSys::VirtualFile file;
};

void Collect(const FileSys::VirtualDir& dir, const std::string& prefix,
             VideoCommon::Nvn::PackageFileList& out, int depth) {
    if (!dir || depth > 64) {
        return;
    }
    for (const auto& file : dir->GetFiles()) {
        if (file) {
            out.push_back({prefix + file->GetName(), std::make_shared<VfsPackageFile>(file)});
        }
    }
    for (const auto& sub : dir->GetSubdirectories()) {
        if (sub) {
            Collect(sub, prefix + sub->GetName() + "/", out, depth + 1);
        }
    }
}

} // namespace

VideoCommon::Nvn::PackageFileList ListPackageFiles(const FileSys::VirtualDir& root) {
    VideoCommon::Nvn::PackageFileList files;
    Collect(root, "", files, 0);
    return files;
}

PackageShaderScan ScanPackageShaders(const FileSys::VirtualDir& root,
                                     const PackageStageVisitor& visit) {
    return VideoCommon::Nvn::ScanPackageShaders(ListPackageFiles(root), visit);
}

u64 PackageFingerprint(const FileSys::VirtualDir& root) {
    return VideoCommon::Nvn::PackageFingerprint(ListPackageFiles(root));
}

} // namespace Core::NvnHle
