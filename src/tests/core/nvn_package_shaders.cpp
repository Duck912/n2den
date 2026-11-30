// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/cityhash.h"
#include "common/zstd_compression.h"
#include "core/file_sys/vfs/vfs_real.h"
#include "core/file_sys/vfs/vfs_vector.h"
#include "core/hle/nvn/package_shaders.h"
#include "video_core/nvn/package_host_fs.h"

namespace {

void Put32(std::vector<u8>& out, size_t at, u32 value) {
    if (out.size() < at + 4) {
        out.resize(at + 4);
    }
    std::memcpy(out.data() + at, &value, 4);
}

void Put64(std::vector<u8>& out, size_t at, u64 value) {
    if (out.size() < at + 8) {
        out.resize(at + 8);
    }
    std::memcpy(out.data() + at, &value, 8);
}

/// One stage as a PMAP holds it: 80-byte header, 0xe0-byte control section, code.
void AppendStage(std::vector<u8>& pmap, u16 stage, const std::vector<u8>& code) {
    constexpr u32 CONTROL_BYTES = 0xe0;
    while (pmap.size() % 4 != 0) {
        pmap.push_back(0);
    }
    const size_t header = pmap.size();
    pmap.resize(header + 80 + CONTROL_BYTES);
    Put32(pmap, header, 1);
    Put32(pmap, header + 4, 2);
    Put32(pmap, header + 8, CONTROL_BYTES + static_cast<u32>(code.size()));
    const size_t c = header + 80;
    Put32(pmap, c, 0x98761234u);
    Put32(pmap, c + 0x30, CONTROL_BYTES);
    Put32(pmap, c + 0x44, static_cast<u32>(code.size()));
    pmap[c + 0x56] = static_cast<u8>(stage);
    pmap.insert(pmap.end(), code.begin(), code.end());
}

std::vector<u8> Content(const char* identifier) {
    std::vector<u8> out(96);
    Put32(out, 0, 0x18);
    std::memcpy(out.data() + 4, identifier, 4);
    return out;
}

std::vector<u8> Code(u8 seed, size_t size) {
    std::vector<u8> code(size);
    for (size_t i = 0; i < size; ++i) {
        code[i] = static_cast<u8>(seed + i * 7);
    }
    return code;
}

struct Package {
    std::vector<u8> catalogue;
    std::vector<u8> pack;
};

struct Chunk {
    u32 pack{};
    bool compress{};
    std::vector<u8> content;
};

Package MakePackage(const std::vector<Chunk>& chunks, u8 pack_id = 0x11) {
    Package out;
    out.pack.assign(64, 0);
    std::memcpy(out.pack.data(), "PDAT", 4);
    Put32(out.pack, 4, 2);
    std::memset(out.pack.data() + 0x18, pack_id, 32);
    out.catalogue.assign(0x84, 0);
    std::memcpy(out.catalogue.data(), "PARC", 4);
    Put32(out.catalogue, 4, 4);
    std::memset(out.catalogue.data() + 0x18, 0x55, 32);
    Put32(out.catalogue, 0x3c, 2);
    std::memset(out.catalogue.data() + 0x44, pack_id, 32);
    std::memset(out.catalogue.data() + 0x64, 0x22, 32);
    // Another section before the table.
    Put32(out.catalogue, out.catalogue.size(), 8 + 16);
    Put32(out.catalogue, out.catalogue.size(), 1);
    out.catalogue.resize(out.catalogue.size() + 16, 0xee);
    Put32(out.catalogue, out.catalogue.size(), static_cast<u32>(64 * chunks.size() + 8));
    Put32(out.catalogue, out.catalogue.size(), static_cast<u32>(chunks.size()));
    u64 other_pack_offset = 64;
    for (const Chunk& chunk : chunks) {
        const std::vector<u8> stored =
            chunk.compress ? Common::Compression::CompressDataZSTDDefault(chunk.content.data(),
                                                                         chunk.content.size())
                           : chunk.content;
        const size_t entry = out.catalogue.size();
        out.catalogue.resize(entry + 64);
        Put32(out.catalogue, entry, chunk.pack);
        Put32(out.catalogue, entry + 4, chunk.compress ? 1 : 0);
        Put64(out.catalogue, entry + 16, stored.size());
        Put64(out.catalogue, entry + 24, chunk.content.size());
        if (chunk.pack == 0) {
            Put64(out.catalogue, entry + 8, out.pack.size());
            out.pack.insert(out.pack.end(), stored.begin(), stored.end());
        } else {
            Put64(out.catalogue, entry + 8, other_pack_offset);
            other_pack_offset += stored.size();
        }
    }
    return out;
}

FileSys::VirtualDir MakeRoot(const Package& package) {
    std::vector<FileSys::VirtualFile> files{
        std::make_shared<FileSys::VectorVfsFile>(package.catalogue, "assets.cat"),
        std::make_shared<FileSys::VectorVfsFile>(package.pack, "assets_a000.dat"),
    };
    auto asset = std::make_shared<FileSys::VectorVfsDirectory>(std::move(files),
                                                               std::vector<FileSys::VirtualDir>{},
                                                               "Asset");
    return std::make_shared<FileSys::VectorVfsDirectory>(
        std::vector<FileSys::VirtualFile>{}, std::vector<FileSys::VirtualDir>{asset}, "");
}

struct Seen {
    u32 stage{};
    std::vector<u8> control;
    std::vector<u8> code;
};

std::vector<Seen> Scan(const FileSys::VirtualDir& root, Core::NvnHle::PackageShaderScan* out = nullptr) {
    std::vector<Seen> seen;
    const auto scan = Core::NvnHle::ScanPackageShaders(
        root, [&](u32 stage, std::span<const u8> control, std::span<const u8> code) {
            seen.push_back({stage, {control.begin(), control.end()}, {code.begin(), code.end()}});
            return true;
        });
    if (out != nullptr) {
        *out = scan;
    }
    return seen;
}

std::vector<Seen> Scan(const VideoCommon::Nvn::PackageFileList& files) {
    std::vector<Seen> seen;
    (void)VideoCommon::Nvn::ScanPackageShaders(
        files, [&](u32 stage, std::span<const u8> control, std::span<const u8> code) {
            seen.push_back({stage, {control.begin(), control.end()}, {code.begin(), code.end()}});
            return true;
        });
    return seen;
}

bool operator==(const Seen& a, const Seen& b) {
    return a.stage == b.stage && a.control == b.control && a.code == b.code;
}

/// A package written to a fresh folder under the temp directory, whose name has non-ASCII
/// characters (given as UTF-8, as an embedder passes it); removed again by the destructor.
struct HostPackage {
    explicit HostPackage(const Package& package) {
        std::random_device random;
        const std::string name = "nvn-package-\xc3\xbc\xe6\x97\xa5-" + std::to_string(random());
        root = std::filesystem::temp_directory_path() / VideoCommon::Nvn::PathFromUtf8(name);
        std::filesystem::create_directories(root / "Asset");
        Write(root / "Asset" / "assets.cat", package.catalogue);
        Write(root / "Asset" / "assets_a000.dat", package.pack);
    }
    ~HostPackage() {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }
    static void Write(const std::filesystem::path& path, const std::vector<u8>& bytes) {
        std::ofstream out{path, std::ios::binary};
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    std::filesystem::path root;
};

/// Order-independent digest of the compute stages, as the renderer's stage hash takes them
/// (first 0x6c control bytes with the unhashed words cleared, then the code).
struct ComputeDigest {
    u64 stages = 0;
    u64 compute = 0;
    u64 compute_bytes = 0;
    u64 digest = 0;
    std::set<u64> unique;

    bool operator()(u32 stage, std::span<const u8> control, std::span<const u8> code) {
        ++stages;
        if (stage == 5) {
            ++compute;
            compute_bytes += code.size();
            std::vector<u8> head(control.begin(), control.begin() + 0x6c);
            std::memset(head.data() + 0x30, 0, 4);
            std::memset(head.data() + 0x48, 0, 8);
            const u64 seed =
                Common::CityHash64(reinterpret_cast<const char*>(head.data()), head.size());
            const u64 hash = Common::CityHash64WithSeed(
                reinterpret_cast<const char*>(code.data()), code.size(), seed);
            if (unique.insert(hash).second) {
                digest += hash;
            }
        }
        return true;
    }
};

std::vector<Chunk> SampleChunks() {
    std::vector<u8> graphics = Content("PMAP");
    AppendStage(graphics, 0, Code(1, 300));
    graphics.resize(graphics.size() + 72); // what sits between two stages of one entry
    AppendStage(graphics, 1, Code(2, 1024));
    std::vector<u8> compute = Content("PMAP");
    AppendStage(compute, 5, Code(3, 5000));
    std::vector<u8> texture = Content("PTEX");
    AppendStage(texture, 5, Code(4, 64)); // not a PMAP: never read as stages
    std::vector<u8> early = Content("PMAP");
    AppendStage(early, 5, Code(5, 64)); // before a non-PMAP entry: outside the run at the end
    return {
        {0, true, early},  {0, false, texture}, {0, true, graphics},
        {0, false, compute}, {1, false, Content("PTEX")},
    };
}

} // namespace

TEST_CASE("PARC catalogue: the stages of the PMAP entries at the end of pack 0", "[nvn-package]") {
    const Package package = MakePackage(SampleChunks());
    Core::NvnHle::PackageShaderScan scan;
    const std::vector<Seen> seen = Scan(MakeRoot(package), &scan);
    REQUIRE(seen.size() == 3);
    REQUIRE(scan.containers["parc"] == 1);
    REQUIRE(scan.containers["pmap"] == 2);
    // Back to front: the stored compute entry, then the compressed graphics pair.
    REQUIRE(seen[0].stage == 5);
    REQUIRE(seen[0].code == Code(3, 5000));
    REQUIRE(seen[1].stage == 0);
    REQUIRE(seen[1].code == Code(1, 300));
    REQUIRE(seen[2].stage == 1);
    REQUIRE(seen[2].code == Code(2, 1024));
    for (const Seen& stage : seen) {
        REQUIRE(stage.control.size() == 0x100);
        // The control section is 0xe0 bytes: what follows it (the code) is not copied.
        REQUIRE(std::vector<u8>(stage.control.begin() + 0xe0, stage.control.end()) ==
                std::vector<u8>(0x20, 0));
    }
}

TEST_CASE("PARC catalogue: malformed input is skipped", "[nvn-package]") {
    Package package = MakePackage(SampleChunks());
    SECTION("the table's count word does not match") {
        Put32(package.catalogue, package.catalogue.size() - 5 * 64 - 4, 4);
        REQUIRE(Scan(MakeRoot(package)).empty());
    }
    SECTION("the pack is another catalogue's") {
        package.pack[0x18] ^= 1;
        REQUIRE(Scan(MakeRoot(package)).empty());
    }
    SECTION("an entry reaches past the end of the pack") {
        Put64(package.catalogue, package.catalogue.size() - 2 * 64 + 16, u64{1} << 40);
        REQUIRE(Scan(MakeRoot(package)).empty());
    }
    SECTION("a stage's code size reaches past its entry") {
        std::vector<Chunk> chunks = SampleChunks();
        Put32(chunks[3].content, 96 + 80 + 0x44, 1u << 20);
        REQUIRE(Scan(MakeRoot(MakePackage(chunks))).size() == 2);
    }
    SECTION("the pack is cut short") {
        package.pack.resize(package.pack.size() - 100);
        REQUIRE(Scan(MakeRoot(package)).empty());
    }
}

TEST_CASE("PARC catalogue: the fingerprint follows the content ids", "[nvn-package]") {
    const u64 first = Core::NvnHle::PackageFingerprint(MakeRoot(MakePackage(SampleChunks())));
    REQUIRE(first != 0);
    REQUIRE(first == Core::NvnHle::PackageFingerprint(MakeRoot(MakePackage(SampleChunks()))));
    REQUIRE(first != Core::NvnHle::PackageFingerprint(MakeRoot(MakePackage(SampleChunks(), 0x12))));
    const auto empty = std::make_shared<FileSys::VectorVfsDirectory>();
    REQUIRE(Core::NvnHle::PackageFingerprint(empty) == 0);
}

TEST_CASE("Package fingerprint without a catalogue follows file names and sizes", "[nvn-package]") {
    const auto root = [](size_t size, const char* name) {
        std::vector<FileSys::VirtualFile> files{
            std::make_shared<FileSys::VectorVfsFile>(std::vector<u8>(size, 1), name),
            std::make_shared<FileSys::VectorVfsFile>(std::vector<u8>(8, 2), "other.bin"),
        };
        return std::make_shared<FileSys::VectorVfsDirectory>(std::move(files));
    };
    const u64 first = Core::NvnHle::PackageFingerprint(root(100, "shaders.bnsh"));
    REQUIRE(first != 0);
    REQUIRE(first == Core::NvnHle::PackageFingerprint(root(100, "shaders.bnsh")));
    REQUIRE(first != Core::NvnHle::PackageFingerprint(root(101, "shaders.bnsh")));
    REQUIRE(first != Core::NvnHle::PackageFingerprint(root(100, "shaders2.bnsh")));
}

TEST_CASE("Host folder package: same stages and fingerprint as through the RomFS", "[nvn-package]") {
    const Package package = MakePackage(SampleChunks());
    const HostPackage host{package};
    const VideoCommon::Nvn::PackageFileList files = VideoCommon::Nvn::ListHostPackageFiles(host.root);
    REQUIRE(files.size() == 2);
    REQUIRE(files[0].path == "Asset/assets.cat");
    REQUIRE(files[1].path == "Asset/assets_a000.dat");
    REQUIRE(files[1].file->Size() == package.pack.size());
    const std::vector<Seen> through_host = Scan(files);
    REQUIRE(through_host.size() == 3);
    REQUIRE(through_host == Scan(MakeRoot(package)));
    REQUIRE(VideoCommon::Nvn::PackageFingerprint(files) ==
            Core::NvnHle::PackageFingerprint(MakeRoot(package)));
    SECTION("reads stop at the end of the file") {
        const auto& pack = *files[1].file;
        std::vector<u8> buffer(16);
        REQUIRE(pack.ReadAt(pack.Size() - 4, buffer) == 4);
        REQUIRE(std::equal(buffer.begin(), buffer.begin() + 4, package.pack.end() - 4));
        REQUIRE(pack.ReadAt(pack.Size(), buffer) == 0);
        REQUIRE(pack.ReadAt(u64{1} << 40, buffer) == 0);
    }
    SECTION("a missing folder has no files") {
        REQUIRE(VideoCommon::Nvn::ListHostPackageFiles(host.root / "missing").empty());
        REQUIRE(VideoCommon::Nvn::PackageFingerprint(
                    VideoCommon::Nvn::ListHostPackageFiles(host.root / "missing")) == 0);
    }
}

// A real title's extracted RomFS (EDEN_TEST_PACKAGE_ROMFS=<folder>): counts and a digest to
// compare with another reader of the same files, through the emulator's RomFS and through the
// host folder adapter (which must agree). Not run without the variable.
TEST_CASE("Package shader scan of an extracted RomFS", "[nvn-package-real][.]") {
    const char* path = std::getenv("EDEN_TEST_PACKAGE_ROMFS");
    if (path == nullptr || *path == '\0') {
        SKIP("EDEN_TEST_PACKAGE_ROMFS is not set");
    }
    FileSys::RealVfsFilesystem filesystem;
    const FileSys::VirtualDir root = filesystem.OpenDirectory(path, FileSys::OpenMode::Read);
    REQUIRE(root != nullptr);
    ComputeDigest vfs;
    const auto scan = Core::NvnHle::ScanPackageShaders(root, std::ref(vfs));
    const u64 fingerprint = Core::NvnHle::PackageFingerprint(root);
    WARN("stages " << vfs.stages << ", compute " << vfs.compute << " (" << vfs.unique.size()
                   << " unique, " << vfs.compute_bytes << " code bytes), digest " << vfs.digest
                   << ", fingerprint " << fingerprint << "; " << scan.Summary());
    REQUIRE(vfs.stages != 0);

    const VideoCommon::Nvn::PackageFileList files =
        VideoCommon::Nvn::ListHostPackageFiles(VideoCommon::Nvn::PathFromUtf8(path));
    ComputeDigest host;
    const auto host_scan = VideoCommon::Nvn::ScanPackageShaders(files, std::ref(host));
    const u64 host_fingerprint = VideoCommon::Nvn::PackageFingerprint(files);
    WARN("host folder: stages " << host.stages << ", compute " << host.compute << ", digest "
                                << host.digest << ", fingerprint " << host_fingerprint << "; "
                                << host_scan.Summary());
    REQUIRE(host.stages == vfs.stages);
    REQUIRE(host.compute == vfs.compute);
    REQUIRE(host.compute_bytes == vfs.compute_bytes);
    REQUIRE(host.digest == vfs.digest);
    REQUIRE(host_fingerprint == fingerprint);
}
