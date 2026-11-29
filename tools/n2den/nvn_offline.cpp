// SPDX-License-Identifier: GPL-3.0-or-later
// Offline translation of one NVN-HLE program exactly as the live replay does it
// (PrepareNvnProgram -> NvnEnvironment -> TranslateNvnStage): the program's own constants (c1) resolve
// its computed-branch tables, and texture handles go through the same texture pass.
//
// usage: nvn_offline <code.bin> <control.bin> <nvn stage: 0 vertex, 1 fragment, 5 compute> <out prefix>
//   code/control: tools/n2den/nvn_store.py <nvn_shader_store.bin> extract <stage hash> <dir>
// Prints the prepare result, the computed-branch tables, every texture descriptor (handle_program=-1:
// a fixed constant-buffer descriptor; otherwise the per-draw handle program it uses), the handle
// programs and records, and writes <prefix>.ir.txt (the IR after translation).
// Build: cmake --build <n2den build dir> --target nvn_offline
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "shader_recompiler/frontend/ir/program.h"
#include "video_core/nvn/shader/nvn_program_map.h"

namespace VC = VideoCommon::Nvn;

static std::vector<unsigned char> ReadAll(const char* path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: nvn_offline <code.bin> <control.bin> <stage> <out prefix>\n");
        return 2;
    }
    const auto code = ReadAll(argv[1]);
    const auto control = ReadAll(argv[2]);
    const auto stage = static_cast<VC::ShaderStage>(std::stoi(argv[3]));
    const std::string prefix = argv[4];
    const auto prepared = VC::PrepareNvnProgram(VC::NvnProgramBinary{
        stage, std::span<const u8>{control.data(), control.size()},
        std::span<const u8>{code.data(), code.size()}});
    std::printf("prepare: error='%s' instructions=%u capture_complete=%d c1_words=%zu tables=%zu\n",
                prepared->error.c_str(), prepared->instruction_count, prepared->capture_complete ? 1 : 0,
                prepared->c1.size(), prepared->indirect_tables.size());
    for (const auto& t : prepared->indirect_tables) {
        std::printf("  table at instruction %u:", t.branch);
        for (const u32 target : t.targets) {
            std::printf(" %#x", target);
        }
        std::printf("\n");
    }
    std::printf("  c1[0..12]:");
    for (size_t i = 0; i < prepared->c1.size() && i < 12; ++i) {
        std::printf(" %08x", prepared->c1[i]);
    }
    std::printf("\n");
    if (!prepared->error.empty()) {
        return 1;
    }
    try {
        VC::NvnEnvironment env{prepared};
        VC::NvnShaderPools pools;
        auto program = VC::TranslateNvnStage(pools, env, VC::MakeReferenceHostInfo());
        std::ofstream(prefix + ".ir.txt") << Shader::IR::DumpProgram(program) << "\n";
        const auto& info = program.info;
        std::printf("translate: ok blocks=%zu textures=%zu images=%zu ssbos=%zu untracked=%u\n",
                    program.blocks.size(), info.texture_descriptors.size(), info.image_descriptors.size(),
                    info.storage_buffers_descriptors.size(), info.untracked_global_accesses);
        for (const auto& d : info.texture_descriptors) {
            std::printf("  texture type=%u cbuf=%u offset=%#x count=%u secondary=%d/%u:%#x handle_program=%d\n",
                        static_cast<u32>(d.type), d.cbuf_index, d.cbuf_offset, d.count,
                        d.has_secondary ? 1 : 0, d.secondary_cbuf_index, d.secondary_cbuf_offset,
                        d.handle_program == ~0U ? -1 : static_cast<int>(d.handle_program));
        }
        for (size_t i = 0; i < info.handle_programs.size(); ++i) {
            std::printf("  handle program %zu:", i);
            for (const u32 w : info.handle_programs[i]) std::printf(" %x", w);
            std::printf("\n");
        }
        for (const auto& r : env.HandleRecords()) {
            std::printf("  handle record bank=%u offset=%#x\n", r.bank, r.offset);
        }
    } catch (const std::exception& e) {
        std::printf("translate: exception %s\n", e.what());
        return 1;
    }
    return 0;
}
