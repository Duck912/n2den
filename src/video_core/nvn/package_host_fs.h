// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include <string_view>

#include "video_core/nvn/package_shaders.h"

namespace VideoCommon::Nvn {

/// The path a UTF-8 string names (on Windows the narrow constructor would use the ANSI code page,
/// so a folder with non-ASCII characters would not open).
[[nodiscard]] std::filesystem::path PathFromUtf8(std::string_view utf8);

/// Every regular file under `root`, an unpacked RomFS folder on disk (a static recompilation keeps
/// the game's data this way), for the package reader: paths relative to `root`, '/'-separated,
/// UTF-8, sorted. Files are opened when the reader reads them; only the ranges it asks for are
/// read (never a whole pack, never a mapping). Symbolic links below `root` are not followed; `root`
/// itself may be one. Empty when `root` is not a readable folder.
[[nodiscard]] PackageFileList ListHostPackageFiles(const std::filesystem::path& root);

} // namespace VideoCommon::Nvn
