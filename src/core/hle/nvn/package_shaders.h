// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"
#include "core/file_sys/vfs/vfs_types.h"
#include "video_core/nvn/package_shaders.h"

namespace Core::NvnHle {

// The package reader lives in video_core/nvn/package_shaders.h (no emulator dependency, shared
// with the n2den_nvnhle library); these run it over the emulator's mounted RomFS.
using VideoCommon::Nvn::PackageShaderScan;
using VideoCommon::Nvn::PackageStageVisitor;

/// Every file under `root`, paths relative to it ('/'-separated), for the package reader.
VideoCommon::Nvn::PackageFileList ListPackageFiles(const FileSys::VirtualDir& root);

/// VideoCommon::Nvn::ScanPackageShaders over `root` (a mounted RomFS: base and update as the game
/// sees it).
PackageShaderScan ScanPackageShaders(const FileSys::VirtualDir& root,
                                     const PackageStageVisitor& visit);

/// VideoCommon::Nvn::PackageFingerprint of the package under `root`.
u64 PackageFingerprint(const FileSys::VirtualDir& root);

} // namespace Core::NvnHle
