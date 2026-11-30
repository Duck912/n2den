// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon::Nvn {

/// One NVN2 shader stage found in a title's package: the control section (always 0x100 bytes, as
/// the recorder copies it from guest memory; zero-padded past the end of its container) and the
/// code area the control section sizes (+0x44). Return false to end the scan.
using PackageStageVisitor =
    std::function<bool(u32 stage, std::span<const u8> control, std::span<const u8> code)>;

/// A file of the package as the reader sees it. The reader asks only for the byte ranges it needs
/// (file heads, a PARC catalogue, windows over the end of its pack), so a multi-GB pack is never
/// read or mapped whole. Used from one thread at a time.
class PackageFile {
public:
    virtual ~PackageFile() = default;
    [[nodiscard]] virtual u64 Size() const = 0;
    /// Reads up to `out.size()` bytes at `offset`; returns how many were read (fewer at the end of
    /// the file, 0 past it or on a read error).
    virtual size_t ReadAt(u64 offset, std::span<u8> out) const = 0;
};

struct PackageFileEntry {
    std::string path; ///< relative to the package root, '/'-separated, UTF-8 ("Asset/assets.cat")
    std::shared_ptr<const PackageFile> file;
};
using PackageFileList = std::vector<PackageFileEntry>;

struct PackageShaderScan {
    u64 files{};              ///< files in the tree
    u64 files_parsed{};       ///< files read whole (a container was recognised or hinted)
    u64 bytes_read{};         ///< bytes read from the package (heads included)
    u64 bytes_inflated{};     ///< zstd output
    u64 stages{};             ///< stages handed to the visitor (duplicates included)
    u64 dictionaries{};       ///< zstd dictionaries loaded
    u64 skipped_files{};      ///< read or inflation failures, too large
    u64 skipped_containers{}; ///< recognised but malformed (never fatal)
    u64 zstd_undecodable{};   ///< zstd files whose first bytes did not inflate (e.g. no dictionary)
    std::map<std::string, u64> containers; ///< parsed containers by kind
    double seconds{};
    bool stopped{}; ///< the visitor ended the scan

    [[nodiscard]] std::string Summary() const;
};

/// Walks the files of a package (a RomFS: base and update as the game sees it) for NVN2 shader
/// stages in the containers games ship them in: BNSH (also inside other files, e.g. shader
/// archives and effect sets), agl's BAHS, NDSR and NDVE, SARC archives of any of these, and zstd
/// frames (with the title's dictionaries when it has a "ZsDic" pack). Container layouts follow the
/// format notes of Longshot's contributors (nx2/bake_ds/romenum.py). Also the PARC catalogue /
/// PDAT asset pack pair (Kirby Air Riders), whose PMAP entries hold the stages: only the catalogue
/// and the run of PMAP entries at the end of the pack are read. Unknown or malformed containers
/// are counted and skipped; nothing is written anywhere. The files come from an adapter: the
/// emulator's RomFS (core/hle/nvn/package_shaders.h) or a folder on disk (package_host_fs.h).
PackageShaderScan ScanPackageShaders(const PackageFileList& files,
                                     const PackageStageVisitor& visit);

/// Identity of the package content for files that must be redone when the game's data changes (a
/// game update): a hash of the content ids and sizes in the headers of its PARC catalogues and
/// their packs (headers only are read); without such a catalogue, a hash of every file's path and
/// size (nothing is read). 0 = no file at all (identity unknown).
u64 PackageFingerprint(const PackageFileList& files);

} // namespace VideoCommon::Nvn
