// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/x64/block_of_code.h"

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    include <windows.h>
#else
#    include <sys/mman.h>
#endif

#ifdef __APPLE__
#    include <errno.h>
#    include <fmt/format.h>
#    include <sys/sysctl.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <shared_mutex>
#include <vector>

#include "common/assert.h"
#include "dynarmic/mcl/bit.hpp"
#include "dynarmic/backend/x64/xbyak.h"

#include "dynarmic/backend/x64/a32_jitstate.h"
#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/hostloc.h"
#include "dynarmic/backend/x64/perf_map.h"
#include "dynarmic/backend/x64/stack_layout.h"

namespace Dynarmic::Backend::X64 {

const Xbyak::Reg64 BlockOfCode::ABI_JIT_PTR = HostLocToReg64(Dynarmic::Backend::X64::ABI_JIT_PTR);
#ifdef _WIN32
const Xbyak::Reg64 BlockOfCode::ABI_RETURN = HostLocToReg64(Dynarmic::Backend::X64::ABI_RETURN);
const Xbyak::Reg64 BlockOfCode::ABI_PARAM1 = HostLocToReg64(Dynarmic::Backend::X64::ABI_PARAM1);
const Xbyak::Reg64 BlockOfCode::ABI_PARAM2 = HostLocToReg64(Dynarmic::Backend::X64::ABI_PARAM2);
const Xbyak::Reg64 BlockOfCode::ABI_PARAM3 = HostLocToReg64(Dynarmic::Backend::X64::ABI_PARAM3);
const Xbyak::Reg64 BlockOfCode::ABI_PARAM4 = HostLocToReg64(Dynarmic::Backend::X64::ABI_PARAM4);
const std::array<Xbyak::Reg64, ABI_PARAM_COUNT> BlockOfCode::ABI_PARAMS = {BlockOfCode::ABI_PARAM1, BlockOfCode::ABI_PARAM2, BlockOfCode::ABI_PARAM3, BlockOfCode::ABI_PARAM4};
#else
const Xbyak::Reg64 BlockOfCode::ABI_RETURN = HostLocToReg64(Dynarmic::Backend::X64::ABI_RETURN);
const Xbyak::Reg64 BlockOfCode::ABI_RETURN2 = HostLocToReg64(Dynarmic::Backend::X64::ABI_RETURN2);
const Xbyak::Reg64 BlockOfCode::ABI_PARAM1 = HostLocToReg64(Dynarmic::Backend::X64::ABI_PARAM1);
const Xbyak::Reg64 BlockOfCode::ABI_PARAM2 = HostLocToReg64(Dynarmic::Backend::X64::ABI_PARAM2);
const Xbyak::Reg64 BlockOfCode::ABI_PARAM3 = HostLocToReg64(Dynarmic::Backend::X64::ABI_PARAM3);
const Xbyak::Reg64 BlockOfCode::ABI_PARAM4 = HostLocToReg64(Dynarmic::Backend::X64::ABI_PARAM4);
const Xbyak::Reg64 BlockOfCode::ABI_PARAM5 = HostLocToReg64(Dynarmic::Backend::X64::ABI_PARAM5);
const Xbyak::Reg64 BlockOfCode::ABI_PARAM6 = HostLocToReg64(Dynarmic::Backend::X64::ABI_PARAM6);
const std::array<Xbyak::Reg64, ABI_PARAM_COUNT> BlockOfCode::ABI_PARAMS = {BlockOfCode::ABI_PARAM1, BlockOfCode::ABI_PARAM2, BlockOfCode::ABI_PARAM3, BlockOfCode::ABI_PARAM4, BlockOfCode::ABI_PARAM5, BlockOfCode::ABI_PARAM6};
#endif

namespace {

constexpr size_t CONSTANT_POOL_SIZE = 2 * 1024 * 1024;
constexpr size_t PRELUDE_COMMIT_SIZE = 16 * 1024 * 1024;

#ifdef DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT
void ProtectMemory(const void* base, size_t size, bool is_executable) {
#    ifdef _WIN32
    DWORD oldProtect = 0;
    VirtualProtect(const_cast<void*>(base), size, is_executable ? PAGE_EXECUTE_READ : PAGE_READWRITE, &oldProtect);
#    else
    static const size_t pageSize = sysconf(_SC_PAGESIZE);
    const size_t iaddr = reinterpret_cast<size_t>(base);
    const size_t roundAddr = iaddr & ~(pageSize - static_cast<size_t>(1));
    const int mode = is_executable ? (PROT_READ | PROT_EXEC) : (PROT_READ | PROT_WRITE);
    mprotect(reinterpret_cast<void*>(roundAddr), size + (iaddr - roundAddr), mode);
#    endif
}
#endif

static const HostFeature features = []() {
    HostFeature f{};
#ifdef DYNARMIC_ENABLE_CPU_FEATURE_DETECTION
    using Cpu = Xbyak::util::Cpu;
    Xbyak::util::Cpu cpu_info{};
    if (cpu_info.has(Cpu::tSSSE3)) f |= HostFeature::SSSE3;
    if (cpu_info.has(Cpu::tSSE41)) f |= HostFeature::SSE41;
    if (cpu_info.has(Cpu::tSSE42)) f |= HostFeature::SSE42;
    if (cpu_info.has(Cpu::tAVX)) f |= HostFeature::AVX;
    if (cpu_info.has(Cpu::tAVX2)) f |= HostFeature::AVX2;
    if (cpu_info.has(Cpu::tAVX512F)) f |= HostFeature::AVX512F;
    if (cpu_info.has(Cpu::tAVX512CD)) f |= HostFeature::AVX512CD;
    if (cpu_info.has(Cpu::tAVX512VL)) f |= HostFeature::AVX512VL;
    if (cpu_info.has(Cpu::tAVX512BW)) f |= HostFeature::AVX512BW;
    if (cpu_info.has(Cpu::tAVX512DQ)) f |= HostFeature::AVX512DQ;
    if (cpu_info.has(Cpu::tAVX512_BITALG)) f |= HostFeature::AVX512BITALG;
    if (cpu_info.has(Cpu::tAVX512VBMI)) f |= HostFeature::AVX512VBMI;
    if (cpu_info.has(Cpu::tPCLMULQDQ)) f |= HostFeature::PCLMULQDQ;
    if (cpu_info.has(Cpu::tF16C)) f |= HostFeature::F16C;
    if (cpu_info.has(Cpu::tFMA)) f |= HostFeature::FMA;
    if (cpu_info.has(Cpu::tAESNI)) f |= HostFeature::AES;
    if (cpu_info.has(Cpu::tSHA)) f |= HostFeature::SHA;
    if (cpu_info.has(Cpu::tPOPCNT)) f |= HostFeature::POPCNT;
    if (cpu_info.has(Cpu::tBMI1)) f |= HostFeature::BMI1;
    if (cpu_info.has(Cpu::tBMI2)) f |= HostFeature::BMI2;
    if (cpu_info.has(Cpu::tLZCNT)) f |= HostFeature::LZCNT;
    if (cpu_info.has(Cpu::tGFNI)) f |= HostFeature::GFNI;
    if (cpu_info.has(Cpu::tWAITPKG)) f |= HostFeature::WAITPKG;
    if (cpu_info.has(Cpu::tBMI2)) {
        // BMI2 instructions such as pdep and pext have been very slow up until Zen 3.
        // Check for Zen 3 or newer by its family (0x19).
        // See also: https://en.wikichip.org/wiki/amd/cpuid
        if (cpu_info.has(Cpu::tAMD)) {
            std::array<u32, 4> data{};
            cpu_info.getCpuid(1, data.data());
            const u32 family_base = mcl::bit::get_bits<8, 11>(data[0]);
            const u32 family_extended = mcl::bit::get_bits<20, 27>(data[0]);
            const u32 family = family_base + family_extended;
            if (family >= 0x19)
                f |= HostFeature::FastBMI2;
        } else {
            f |= HostFeature::FastBMI2;
        }
    }
    return f;
#endif
}();
HostFeature GetHostFeatures() {
    return features;
}

#ifdef __APPLE__
bool IsUnderRosetta() {
    int result = 0;
    size_t result_size = sizeof(result);
    if (sysctlbyname("sysctl.proc_translated", &result, &result_size, nullptr, 0) == -1) {
        if (errno != ENOENT)
            fmt::print("IsUnderRosetta: Failed to detect Rosetta state, assuming not under Rosetta");
        return false;
    }
    return result != 0;
}
#endif

#ifdef _WIN32
std::pair<u64, u64> ModuleRangeForAllocator();

/// EDEN_TEST_JIT_BELOW_EXE=1 (test switch): each code buffer is placed 2.25-8 GiB below the executable
/// instead of on the C runtime heap, the layout Wine/Proton gives (Legion Go S: buffer 0xa0001000, exe
/// 0x140000000), so faults seen only there can be reproduced on Windows.
struct BelowExeAllocator final : Xbyak::Allocator {
    uint8_t* alloc(size_t size) override {
        size = (size + 0xFFFF) & ~size_t{0xFFFF};
        if (low) {
            // =2: below 4 GiB, top down from 0xE0000000, as Wine placed them (0xa0001000 on the Legion Go S).
            for (u64 top = 0xE000'0000; top >= size + 0x1000'0000; top -= 0x200'0000) {
                const u64 address = (top - size) & ~u64{0xFFFF};
                if (void* p = VirtualAlloc(reinterpret_cast<void*>(address), size, MEM_RESERVE | MEM_COMMIT,
                                           PAGE_READWRITE)) {
                    fmt::print(stderr, "dynarmic: code buffer {} MiB at {:016x} (EDEN_TEST_JIT_BELOW_EXE=2)\n",
                               size >> 20, address);
                    return static_cast<uint8_t*>(p);
                }
            }
        }
        const u64 exe = ModuleRangeForAllocator().first;
        for (u64 distance = 0x9000'0000; exe != 0 && distance <= 0x2'0000'0000 && distance + size < exe;
             distance += 0x400'0000) {
            const u64 address = (exe - distance - size) & ~u64{0xFFFF};
            if (void* p = VirtualAlloc(reinterpret_cast<void*>(address), size, MEM_RESERVE | MEM_COMMIT,
                                       PAGE_READWRITE)) {
                fmt::print(stderr, "dynarmic: code buffer {} MiB at {:016x}, {:#x} below the executable at {:016x} "
                           "(EDEN_TEST_JIT_BELOW_EXE)\n", size >> 20, address, exe - address, exe);
                return static_cast<uint8_t*>(p);
            }
        }
        return static_cast<uint8_t*>(VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    }
    void free(uint8_t* p) override {
        VirtualFree(p, 0, MEM_RELEASE);
    }
    bool low = false;
};

Xbyak::Allocator* CodeAllocator() {
    static const char mode = [] {
        const char* value = std::getenv("EDEN_TEST_JIT_BELOW_EXE");
        return value != nullptr ? value[0] : '0';
    }();
    static BelowExeAllocator allocator = [] {
        BelowExeAllocator a;
        a.low = mode == '2';
        return a;
    }();
    return mode == '1' || mode == '2' ? &allocator : nullptr;
}
#else
Xbyak::Allocator* CodeAllocator() {
    return nullptr;
}
#endif

thread_local const void* t_fault_context = nullptr;

}  // anonymous namespace

const void*& FaultContextSlot() {
    return t_fault_context;
}

bool FaultContextRegisters(std::array<u64, 16>& out) {
#ifdef _WIN32
    const auto* ctx = static_cast<const CONTEXT*>(t_fault_context);
    if (ctx == nullptr) {
        return false;
    }
    out = {ctx->Rax, ctx->Rbx, ctx->Rcx, ctx->Rdx, ctx->Rsi, ctx->Rdi, ctx->Rbp, ctx->R8,
           ctx->R9,  ctx->R10, ctx->R11, ctx->R12, ctx->R13, ctx->R14, ctx->R15, ctx->Rsp};
    return true;
#else
    (void)out;
    return false;
#endif
}

BlockOfCode::BlockOfCode(RunCodeCallbacks cb, JitStateInfo jsi, size_t total_code_size, std::function<void(BlockOfCode&)> rcp)
    : Xbyak::CodeGenerator(total_code_size
#ifdef DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT
        , Xbyak::DontSetProtectRWE
#else
        , nullptr //Allow RWE
#endif
        , CodeAllocator())
    , constant_pool(*this, CONSTANT_POOL_SIZE)
    , jsi(jsi)
    , cb(std::move(cb))
{
    EnableWriting();
    EnsureMemoryCommitted(PRELUDE_COMMIT_SIZE);
    GenRunCode(rcp);
}

u64 BlockOfCode::HostFeatureBits() const noexcept {
    return static_cast<u64>(GetHostFeatures());
}

bool BlockOfCode::HasHostFeature(HostFeature feature) const noexcept {
    return (GetHostFeatures() & feature) == feature;
}

void BlockOfCode::PreludeComplete() {
    prelude_complete = true;
    code_begin = getCurr();
    ClearCache();
    DisableWriting();
}

void BlockOfCode::EnableWriting() {
#ifdef DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT
#    ifdef _WIN32
    ProtectMemory(getCode(), committed_size, false);
#    else
    ProtectMemory(getCode(), maxSize_, false);
#    endif
#endif
}

void BlockOfCode::DisableWriting() {
#ifdef DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT
#    ifdef _WIN32
    ProtectMemory(getCode(), committed_size, true);
#    else
    ProtectMemory(getCode(), maxSize_, true);
#    endif
#endif
}

void BlockOfCode::ClearCache() {
    ASSERT(prelude_complete);
    SetCodePtr(code_begin);
}

size_t BlockOfCode::SpaceRemaining() const {
    ASSERT(prelude_complete);
    const u8* current_ptr = getCurr<const u8*>();
    if (current_ptr >= &top_[maxSize_])
        return 0;
    return &top_[maxSize_] - current_ptr;
}

void BlockOfCode::EnsureMemoryCommitted([[maybe_unused]] size_t codesize) {
#ifdef _WIN32
    if (committed_size < size_ + codesize) {
        committed_size = std::min<size_t>(maxSize_, committed_size + codesize);
#    ifdef DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT
        VirtualAlloc(top_, committed_size, MEM_COMMIT, PAGE_READWRITE);
#    else
        VirtualAlloc(top_, committed_size, MEM_COMMIT, PAGE_EXECUTE_READWRITE);
#    endif
    }
#endif
}

HaltReason BlockOfCode::RunCode(void* jit_state, CodePtr code_ptr) const {
    return run_code(jit_state, code_ptr);
}

HaltReason BlockOfCode::StepCode(void* jit_state, CodePtr code_ptr) const {
    return step_code(jit_state, code_ptr);
}

void BlockOfCode::ReturnFromRunCode(bool mxcsr_already_exited) {
    size_t index = 0;
    if (mxcsr_already_exited)
        index |= MXCSR_ALREADY_EXITED;
    jmp(return_from_run_code[index]);
}

void BlockOfCode::ForceReturnFromRunCode(bool mxcsr_already_exited) {
    size_t index = FORCE_RETURN;
    if (mxcsr_already_exited)
        index |= MXCSR_ALREADY_EXITED;
    jmp(return_from_run_code[index]);
}

void BlockOfCode::GenRunCode(std::function<void(BlockOfCode&)> rcp) {
    Xbyak::Label return_to_caller, return_to_caller_mxcsr_already_exited;

    align();
    run_code = getCurr<RunCodeFuncType>();

    // This serves two purposes:
    // 1. It saves all the registers we as a callee need to save.
    // 2. It aligns the stack so that the code the JIT emits can assume
    //    that the stack is appropriately aligned for CALLs.
    ABI_PushCalleeSaveRegistersAndAdjustStack(*this, sizeof(StackLayout));

    mov(ABI_JIT_PTR, ABI_PARAM1);
    mov(rbx, ABI_PARAM2); // save temporarily in non-volatile register

    if (cb.enable_cycle_counting) {
        cb.GetTicksRemaining.EmitCall(*this);
        mov(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_to_run)], ABI_RETURN);
        mov(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], ABI_RETURN);
    }

    // r14 = page table
    // r13 = fastmem pointer
    rcp(*this);

    cmp(dword[ABI_JIT_PTR + jsi.offsetof_halt_reason], 0);
    jne(return_to_caller_mxcsr_already_exited, T_NEAR);

    SwitchMxcsrOnEntry();
    jmp(rbx);

    align();
    step_code = getCurr<RunCodeFuncType>();

    ABI_PushCalleeSaveRegistersAndAdjustStack(*this, sizeof(StackLayout));

    mov(ABI_JIT_PTR, ABI_PARAM1);

    if (cb.enable_cycle_counting) {
        mov(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_to_run)], 1);
        mov(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], 1);
    }

    rcp(*this);

    cmp(dword[ABI_JIT_PTR + jsi.offsetof_halt_reason], 0);
    jne(return_to_caller_mxcsr_already_exited, T_NEAR);
    lock(); or_(dword[ABI_JIT_PTR + jsi.offsetof_halt_reason], u32(HaltReason::Step));

    SwitchMxcsrOnEntry();
    jmp(ABI_PARAM2);

    // Dispatcher loop

    align();
    return_from_run_code[0] = getCurr<const void*>();

    cmp(dword[ABI_JIT_PTR + jsi.offsetof_halt_reason], 0);
    jne(return_to_caller);
    if (cb.enable_cycle_counting) {
        cmp(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], 0);
        jng(return_to_caller);
    }
    cb.LookupBlock.EmitCall(*this);
    jmp(ABI_RETURN);

    align();
    return_from_run_code[MXCSR_ALREADY_EXITED] = getCurr<const void*>();

    cmp(dword[ABI_JIT_PTR + jsi.offsetof_halt_reason], 0);
    jne(return_to_caller_mxcsr_already_exited);
    if (cb.enable_cycle_counting) {
        cmp(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], 0);
        jng(return_to_caller_mxcsr_already_exited);
    }
    SwitchMxcsrOnEntry();
    cb.LookupBlock.EmitCall(*this);
    jmp(ABI_RETURN);

    align();
    return_from_run_code[FORCE_RETURN] = getCurr<const void*>();
    L(return_to_caller);

    SwitchMxcsrOnExit();
    // fallthrough

    return_from_run_code[MXCSR_ALREADY_EXITED | FORCE_RETURN] = getCurr<const void*>();
    L(return_to_caller_mxcsr_already_exited);

    if (cb.enable_cycle_counting) {
        cb.AddTicks.EmitCall(*this, [this](RegList param) {
            mov(param[0], qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_to_run)]);
            sub(param[0], qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)]);
        });
    }

    xor_(eax, eax);
    xchg(dword[ABI_JIT_PTR + jsi.offsetof_halt_reason], eax);

    ABI_PopCalleeSaveRegistersAndAdjustStack(*this, sizeof(StackLayout));
    ret();

    PerfMapRegister(run_code, getCurr(), "dynarmic_dispatcher");
}

void BlockOfCode::SwitchMxcsrOnEntry() {
    stmxcsr(dword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, save_host_MXCSR)]);
    ldmxcsr(dword[ABI_JIT_PTR + jsi.offsetof_guest_MXCSR]);
}

void BlockOfCode::SwitchMxcsrOnExit() {
    stmxcsr(dword[ABI_JIT_PTR + jsi.offsetof_guest_MXCSR]);
    ldmxcsr(dword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, save_host_MXCSR)]);
}

void BlockOfCode::EnterStandardASIMD() {
    stmxcsr(dword[ABI_JIT_PTR + jsi.offsetof_guest_MXCSR]);
    ldmxcsr(dword[ABI_JIT_PTR + jsi.offsetof_asimd_MXCSR]);
}

void BlockOfCode::LeaveStandardASIMD() {
    stmxcsr(dword[ABI_JIT_PTR + jsi.offsetof_asimd_MXCSR]);
    ldmxcsr(dword[ABI_JIT_PTR + jsi.offsetof_guest_MXCSR]);
}

void BlockOfCode::UpdateTicks() {
    if (!cb.enable_cycle_counting) {
        return;
    }

    cb.AddTicks.EmitCall(*this, [this](RegList param) {
        mov(param[0], qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_to_run)]);
        sub(param[0], qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)]);
    });

    cb.GetTicksRemaining.EmitCall(*this);
    mov(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_to_run)], ABI_RETURN);
    mov(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], ABI_RETURN);
}

void BlockOfCode::LookupBlock() {
    cb.LookupBlock.EmitCall(*this);
}

void BlockOfCode::LoadRequiredFlagsForCondFromRax(IR::Cond cond) {
#ifdef __APPLE__
    static const bool is_rosetta = IsUnderRosetta();
#endif

    // sahf restores SF, ZF, CF
    // add al, 0x7F restores OF

    switch (cond) {
    case IR::Cond::EQ:  // z
    case IR::Cond::NE:  // !z
    case IR::Cond::CS:  // c
    case IR::Cond::CC:  // !c
    case IR::Cond::MI:  // n
    case IR::Cond::PL:  // !n
        sahf();
        break;
    case IR::Cond::VS:  // v
    case IR::Cond::VC:  // !v
        cmp(al, 0x81);
        break;
    case IR::Cond::HI:  // c & !z
    case IR::Cond::LS:  // !c | z
        sahf();
        cmc();
        break;
    case IR::Cond::GE:  // n == v
    case IR::Cond::LT:  // n != v
    case IR::Cond::GT:  // !z & (n == v)
    case IR::Cond::LE:  // z | (n != v)
#ifdef __APPLE__
        if (is_rosetta) {
            shl(al, 3);
            xchg(al, ah);
            push(rax);
            popf();
            break;
        }
#endif
        cmp(al, 0x81);
        sahf();
        break;
    case IR::Cond::AL:
    case IR::Cond::NV:
        break;
    default:
        UNREACHABLE();
    }
}

Xbyak::Address BlockOfCode::Const(const Xbyak::AddressFrame& frame, u64 lower, u64 upper) {
    if (native_recording) {
        // Block-local: emitted after the block by EmitNativeConstants, so the block stays relocatable.
        auto& rec = *native_recording;
        for (size_t i = 0; i < rec.constant_values.size(); ++i) {
            if (rec.constant_values[i] == std::pair{lower, upper}) {
                return frame[rip + rec.constant_labels[i]];
            }
        }
        rec.constant_values.emplace_back(lower, upper);
        return frame[rip + rec.constant_labels.emplace_back()];
    }
    return constant_pool.GetConstant(*this, frame, lower, upper);
}

// ---- Relocatable code (native_cache.h) ----

std::pair<u64, u64> NativeModuleRange() {
    static const std::pair<u64, u64> range = []() -> std::pair<u64, u64> {
#ifdef _WIN32
        HMODULE module = nullptr;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                reinterpret_cast<LPCWSTR>(&NativeModuleRange), &module)) {
            return {0, 0};
        }
        const auto base = reinterpret_cast<const u8*>(module);
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
        return {reinterpret_cast<u64>(base), reinterpret_cast<u64>(base) + nt->OptionalHeader.SizeOfImage};
#else
        return {0, 0};  // not determined: host function pointers make a block non-relocatable
#endif
    }();
    return range;
}

#ifdef _WIN32
namespace {
std::pair<u64, u64> ModuleRangeForAllocator() {
    return NativeModuleRange();
}
}  // namespace
#endif

u64 NativeModuleIdentity() {
#ifdef _WIN32
    const auto [base, end] = NativeModuleRange();
    if (base == 0) {
        return 0;
    }
    const auto* p = reinterpret_cast<const u8*>(base);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(p + reinterpret_cast<const IMAGE_DOS_HEADER*>(p)->e_lfanew);
    return (u64{nt->FileHeader.TimeDateStamp} << 32) ^ (u64{nt->OptionalHeader.SizeOfImage} << 8)
         ^ u64{nt->OptionalHeader.AddressOfEntryPoint} ^ (end - base);
#else
    return 0;
#endif
}

namespace {
bool InNativeModule(u64 value) {
    const auto [base, end] = NativeModuleRange();
    return value >= base && value < end;
}

/// Mapped (committed or reserved) regions of the process, sorted, from a walk of the address space.
/// Refreshed every 65536 recorded blocks: what a JIT embeds (callbacks, monitors, configuration) exists
/// before code is emitted, so a slightly old map still holds it.
struct HostMemoryMap {
    std::shared_mutex mutex;
    std::vector<std::pair<u64, u64>> regions;
    std::atomic<u32> recordings_since_refresh{~u32{0}};

    void RefreshIfDue() {
        if (recordings_since_refresh.fetch_add(1, std::memory_order_relaxed) < 65536) {
            return;
        }
        std::vector<std::pair<u64, u64>> fresh;
#ifdef _WIN32
        u64 address = 0x10000;
        MEMORY_BASIC_INFORMATION info{};
        while (address < (u64{1} << 47) && VirtualQuery(reinterpret_cast<LPCVOID>(address), &info, sizeof(info)) != 0) {
            const u64 start = reinterpret_cast<u64>(info.BaseAddress);
            const u64 end = start + info.RegionSize;
            if (info.State != MEM_FREE) {
                if (!fresh.empty() && fresh.back().second == start) {
                    fresh.back().second = end;
                } else {
                    fresh.emplace_back(start, end);
                }
            }
            if (end <= address) {
                break;
            }
            address = end;
        }
#endif
        std::unique_lock lock{mutex};
        regions = std::move(fresh);
        recordings_since_refresh.store(0, std::memory_order_relaxed);
    }

    bool Contains(u64 value) {
        std::shared_lock lock{mutex};
        auto it = std::upper_bound(regions.begin(), regions.end(), value, [](u64 v, const std::pair<u64, u64>& r) { return v < r.first; });
        return it != regions.begin() && value < std::prev(it)->second;
    }
};

HostMemoryMap& GetHostMemoryMap() {
    static HostMemoryMap map;
    return map;
}

/// Whether value is an address of mapped host memory.
bool IsHostAddress(u64 value) {
    if (value < 0x10000 || value >= (u64{1} << 47)) {
        return false;
    }
#ifdef _WIN32
    return GetHostMemoryMap().Contains(value);
#else
    return true;  // conservatively treat as an address
#endif
}
}  // namespace

void BlockOfCode::BeginNativeRecording() {
    ASSERT(!native_recording);
    GetHostMemoryMap().RefreshIfDue();
    native_recording.emplace();
    native_recording->begin = getCurr();
}

void BlockOfCode::EmitNativeConstants() {
    auto& rec = *native_recording;
    if (rec.constant_values.empty()) {
        return;
    }
    align(16);
    for (size_t i = 0; i < rec.constant_values.size(); ++i) {
        L(rec.constant_labels[i]);
        dq(rec.constant_values[i].first);
        dq(rec.constant_values[i].second);
    }
}

NativeRecording BlockOfCode::EndNativeRecording() {
    NativeRecording rec = std::move(*native_recording);
    native_recording.reset();
    return rec;
}

void BlockOfCode::MarkNotRelocatable(const char* reason) {
    if (native_recording && !native_recording->not_relocatable) {
        native_recording->not_relocatable = reason;
    }
}

bool BlockOfCode::InNativePatchSite(u32 offset) const {
    for (const auto& site : native_recording->patch_sites) {
        if (offset >= site.offset && offset < site.offset + PatchSiteSize(site.kind)) {
            return true;
        }
    }
    return false;
}

void BlockOfCode::EmitMovImm64(const Xbyak::Reg64& reg, u64 value) {
    // mov r64, imm64 (REX.W B8+r io): always ten bytes, whatever the value.
    db(0x48 | (reg.getIdx() >= 8 ? 1 : 0));
    db(0xB8 + (reg.getIdx() & 7));
    dq(value);
}

void BlockOfCode::MovHostPointer(const Xbyak::Reg64& reg, const void* pointer) {
    if (!native_recording) {
        Xbyak::CodeGenerator::mov(reg, reinterpret_cast<u64>(pointer));
        return;
    }
    const u64 value = reinterpret_cast<u64>(pointer);
    EmitMovImm64(reg, value);
    const u32 offset = NativeOffset(getCurr()) - 8;
    if (InNativePatchSite(offset)) {
        return;
    }
    const u64 space = reinterpret_cast<u64>(CodeSpaceStart());
    if (native_symbol_lookup) {
        if (const auto symbol = native_symbol_lookup(value)) {
            native_recording->relocs.push_back({offset, NativeRelocKind::SymbolAbs64, *symbol});
            return;
        }
    }
    if (InNativeModule(value)) {
        native_recording->relocs.push_back({offset, NativeRelocKind::ModuleAbs64, value - NativeModuleRange().first});
    } else if (value >= space && value < reinterpret_cast<u64>(code_begin)) {
        native_recording->relocs.push_back({offset, NativeRelocKind::CodeAbs64, value - space});
    } else {
        MarkNotRelocatable("host pointer that is neither in the module, the prelude, nor a known JIT object");
    }
}

void BlockOfCode::MovSymbol(const Xbyak::Reg64& reg, u32 symbol, const volatile void* pointer) {
    if (!native_recording) {
        Xbyak::CodeGenerator::mov(reg, reinterpret_cast<u64>(pointer));
        return;
    }
    EmitMovImm64(reg, reinterpret_cast<u64>(pointer));
    native_recording->relocs.push_back({NativeOffset(getCurr()) - 8, NativeRelocKind::SymbolAbs64, symbol});
}

void BlockOfCode::RecordNativeBranch(const void* target) {
    if (!native_recording) {
        return;
    }
    const u32 offset = NativeOffset(getCurr()) - 4;  // rel32 is the last field of these branches
    if (InNativePatchSite(offset)) {
        return;
    }
    const auto t = reinterpret_cast<const u8*>(target);
    if (t >= native_recording->begin && t < getCurr()) {
        return;  // within the block: relative, moves with it
    }
    if (t >= CodeSpaceStart() && t < static_cast<const u8*>(code_begin)) {
        native_recording->relocs.push_back({offset, NativeRelocKind::CodeRel32, u64(t - CodeSpaceStart())});
    } else if (InNativeModule(reinterpret_cast<u64>(t))) {
        native_recording->relocs.push_back({offset, NativeRelocKind::ModuleRel32, reinterpret_cast<u64>(t) - NativeModuleRange().first});
    } else {
        MarkNotRelocatable("branch to code that is neither the prelude nor the module");
    }
}

void BlockOfCode::CheckNativeImmediate(u64 imm) {
    // Host addresses must go through MovHostPointer/MovSymbol. Patch sites are rewritten on load.
    if (!native_recording->not_relocatable && IsHostAddress(imm) && !InNativePatchSite(NativeOffset(getCurr()))) {
        MarkNotRelocatable("unrecorded immediate that is a host address");
    }
}

void BlockOfCode::RecordNativePatchSite(u32 kind, u64 target) {
    if (native_recording) {
        native_recording->patch_sites.push_back({NativeOffset(getCurr()), kind, target});
    }
}

void BlockOfCode::RecordNativeFastmem(const void* rip_, const void* resume_rip, const void* callback, u32 inst_name, bool recompile, u64 location) {
    if (!native_recording) {
        return;
    }
    const auto cb = reinterpret_cast<const u8*>(callback);
    if (cb < CodeSpaceStart() || cb >= static_cast<const u8*>(code_begin)) {
        MarkNotRelocatable("fastmem callback outside the prelude");
        return;
    }
    native_recording->fastmem.push_back({NativeOffset(static_cast<const u8*>(rip_)), NativeOffset(static_cast<const u8*>(resume_rip)),
                                         static_cast<u32>(cb - CodeSpaceStart()), inst_name, recompile, location});
}

CodePtr BlockOfCode::GetCodeBegin() const {
    return code_begin;
}

size_t BlockOfCode::GetTotalCodeSize() const {
    return maxSize_;
}

void* BlockOfCode::AllocateFromCodeSpace(size_t alloc_size) {
    if (size_ + alloc_size >= maxSize_) {
        using Xbyak::Error;
        XBYAK_THROW(Xbyak::ERR_CODE_IS_TOO_BIG);
    }

    EnsureMemoryCommitted(alloc_size);

    void* ret = getCurr<void*>();
    size_ += alloc_size;
    memset(ret, 0, alloc_size);
    return ret;
}

void BlockOfCode::SetCodePtr(CodePtr code_ptr) {
    // The "size" defines where top_, the insertion point, is.
    size_t required_size = reinterpret_cast<const u8*>(code_ptr) - getCode();
    setSize(required_size);
}

void BlockOfCode::EnsurePatchLocationSize(CodePtr begin, size_t size) {
    size_t current_size = getCurr<const u8*>() - reinterpret_cast<const u8*>(begin);
    ASSERT(current_size <= size);
    nop(size - current_size);
}

}  // namespace Dynarmic::Backend::X64
