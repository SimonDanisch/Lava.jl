# Tier 1: no Workgroup pointer is ever stepped with `OpPtrAccessChain`; every step
# folds into the index of the array (or vector) the pointer points into.
#
# `gep <4 x float>, @tile, %v` followed by `gep i8, %that, %row * 16LD` (the shape of
# MantleBLAS's staging store under Julia 1.13) was emitted as `OpAccessChain` to the
# vector and `OpPtrAccessChain` by `row * LD` off it, with `ArrayStride 16`. spirv-val
# accepts that and RADV and lavapipe compute it as written, but NVIDIA (driver 512.36,
# RTX 3070 Laptop) stepped the element pointer by the 4-byte component instead of the
# 16-byte stride, and the GEMM's shared tiles got the wrong rows. Now it is one
# `OpAccessChain` from the array with index `v + row * LD`, which every driver reads the
# same. The values are checked on lavapipe in `test/execution/runtests.jl`.
#
# The other steps that used to become a Workgroup `OpPtrAccessChain`, emitted from IR
# directly: a step off a pointer to one component of a vector array, in components
# and in bytes, and the 1-based constant pointer one record before an array of structs.

using Test, Lava, LLVM
if !@isdefined(SPIRVTestUtils)
    include(joinpath(@__DIR__, "..", "spirv_test_utils.jl"))
end
import .SPIRVTestUtils: compile_and_disasm
include(joinpath(@__DIR__, "..", "fixtures", "workgroup_row_steps.jl"))

"Every `OpPtrAccessChain` in `disasm` whose result is a Workgroup pointer."
function workgroup_pointer_steps(disasm::AbstractString)
    workgroup = Set(m[1] for m in eachmatch(r"(%\S+) = OpTypePointer Workgroup ", disasm))
    return [m.match for m in eachmatch(r"%\S+ = OpPtrAccessChain (%\S+) [^\n]*", disasm)
            if m[1] in workgroup]
end

@testset "Byte steps off workgroup vector pointers" begin
    out = Lava.LavaDeviceArray{Float32,1}
    for LD in (4, 5, 6)
        d, bytes = compile_and_disasm(workgroup_row_steps!, Tuple{out,Val{LD}}; workgroup_size=(64, 1, 1))
        @test Lava.validate_spirv(bytes) === nothing
        @test isempty(workgroup_pointer_steps(d))

        d, bytes = compile_and_disasm(workgroup_staging_rows!, Tuple{out,Int32,Val{LD}}; workgroup_size=(64, 1, 1))
        @test Lava.validate_spirv(bytes) === nothing
        @test isempty(workgroup_pointer_steps(d))
        @test occursin("OpLoopMerge", d)
    end
end

const IR_WORKGROUP_POINTER_STEPS = """
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-G1-n8:16:32:64"
target triple = "spirv64-unknown-unknown-unknown"

@tile = internal addrspace(3) global [64 x <4 x float>] undef, align 16
@records = internal addrspace(3) global [16 x { i32, i32 }] undef, align 4
@__spirv_BuiltInLocalInvocationId = external addrspace(7) global <3 x i32>

define void @main() {
entry:
  %id = load <3 x i32>, ptr addrspace(7) @__spirv_BuiltInLocalInvocationId, align 16
  %x = extractelement <3 x i32> %id, i64 0
  %i = zext i32 %x to i64
  %component = getelementptr float, ptr addrspace(3) @tile, i64 %i
  %next = getelementptr float, ptr addrspace(3) %component, i64 %i
  store float 1.0, ptr addrspace(3) %next, align 4
  %bytes = shl i64 %i, 3
  %far = getelementptr i8, ptr addrspace(3) %component, i64 %bytes
  store float 2.0, ptr addrspace(3) %far, align 4
  %record = shl i64 %i, 3
  %field_offset = or disjoint i64 %record, 4
  %field = getelementptr i8, ptr addrspace(3) getelementptr ([16 x { i32, i32 }], ptr addrspace(3) @records, i64 -1, i64 15), i64 %field_offset
  store i32 %x, ptr addrspace(3) %field, align 4
  %second = getelementptr { i32, i32 }, ptr addrspace(3) getelementptr ([16 x { i32, i32 }], ptr addrspace(3) @records, i64 -1, i64 15), i64 %i, i32 1
  store i32 %x, ptr addrspace(3) %second, align 4
  ret void
}
"""

@testset "Steps off workgroup component and record pointers" begin
    LLVM.Context() do _
        mod = parse(LLVM.Module, IR_WORKGROUP_POINTER_STEPS)
        bytes, _ = Lava.emit_spirv_from_llvm(mod, "main", (64, 1, 1))
        @test Lava.validate_spirv(bytes) === nothing
        d = Lava.disassemble_spirv(bytes)
        @test isempty(workgroup_pointer_steps(d))
        # The component pointer and both steps off it index a vector and a component.
        @test count(r"OpAccessChain %_ptr_Workgroup_float %\w+ %\w+ %\w+", d) == 3
        # Both record pointers index the array from one before it, then the field.
        @test count(r"OpIAdd %uint %uint_4294967295 %\w+", d) == 2
        @test count(r"OpAccessChain %_ptr_Workgroup_uint %\w+ %\w+ %uint_1\b", d) == 2
    end
end

# `tile[K - s + t]` on a workgroup array of `K` elements: LLVM moves the constant out of
# the index into one step over the whole array, `gep [K x T], @tile, 1, %j`. The array
# variable is one array, so this is its element `K + j`; the same for a Function alloca
# and for the outer index of a nested array.
const IR_WHOLE_ARRAY_STEPS = """
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-G1-n8:16:32:64"
target triple = "spirv64-unknown-unknown-unknown"

@cand = internal addrspace(3) global [300 x i32] undef, align 4
@grid = internal addrspace(3) global [4 x [8 x i32]] undef, align 4
@__spirv_BuiltInLocalInvocationId = external addrspace(7) global <3 x i32>

define void @main() {
entry:
  %local = alloca [8 x i32], align 4
  %id = load <3 x i32>, ptr addrspace(7) @__spirv_BuiltInLocalInvocationId, align 16
  %x = extractelement <3 x i32> %id, i64 0
  %i = zext i32 %x to i64
  %j = sub i64 %i, 299
  %tail = getelementptr [300 x i32], ptr addrspace(3) @cand, i64 1, i64 %j
  store i32 %x, ptr addrspace(3) %tail, align 4
  %r = and i64 %i, 3
  %c = and i64 %i, 7
  %cell = getelementptr [4 x [8 x i32]], ptr addrspace(3) @grid, i64 -1, i64 %r, i64 %c
  store i32 %x, ptr addrspace(3) %cell, align 4
  %k = sub i64 %c, 8
  %slot = getelementptr [8 x i32], ptr %local, i64 1, i64 %k
  store i32 %x, ptr %slot, align 4
  %read = getelementptr [8 x i32], ptr %local, i64 0, i64 %c
  %v = load i32, ptr %read, align 4
  store i32 %v, ptr addrspace(3) @cand, align 4
  ret void
}
"""

@testset "Whole-array steps off array variables" begin
    LLVM.Context() do _
        mod = parse(LLVM.Module, IR_WHOLE_ARRAY_STEPS)
        bytes, _ = Lava.emit_spirv_from_llvm(mod, "main", (64, 1, 1))
        @test Lava.validate_spirv(bytes) === nothing
        d = Lava.disassemble_spirv(bytes)
        @test !occursin("OpPtrAccessChain", d)
        # `1 * 300 + j`, `-1 * 4 + r` (then `c`) and `1 * 8 + k`, each one index.
        @test occursin(r"OpIMul %uint %uint_1 %uint_300", d)
        @test occursin(r"OpIMul %uint %uint_4294967295 %uint_4", d)
        @test occursin(r"OpIMul %uint %uint_1 %uint_8", d)
    end
    include(joinpath(@__DIR__, "..", "fixtures", "workgroup_whole_array_steps.jl"))
    d, bytes = compile_and_disasm(workgroup_tail_writes!, Tuple{Lava.LavaDeviceArray{Int32,1},Int32}; workgroup_size=(64, 1, 1))
    @test Lava.validate_spirv(bytes) === nothing
    @test isempty(workgroup_pointer_steps(d))
end
