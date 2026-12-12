# Accesses of another type through a pointer to one component of a workgroup vector.
#
# `emit_gep!` lowers `gep half` on a `[N x <4 x half>]` workgroup array to an access
# chain to one half (vector `i ÷ 4`, component `i % 4`). Loads and stores through that
# pointer used the LLVM access type, so a `load <2 x i32>` became `OpLoad %v2uint` of
# a `%_ptr_Workgroup_half`, which spirv-val refuses ("OpLoad Result Type does not
# match Pointer's type"). RADV rejected the module; Mantle's
# `test_shared_vector_access.jl` (`shared_matrix_words`) surfaced it, where the
# one-based index of `reinterpret(NTuple{2,VecElement{UInt32}}, sh)[i]` reaches the
# emitter as such a GEP once `fixup_negative_wg_constexprs!` folds the `-1`.
#
# An access as wide as the vector and aligned to it now reads or writes the whole
# vector; any other reads or writes every component it spans, which may cross
# into the next vector, and the value is bitcast. The device side, by value, is
# Mantle's `test_shared_vector_access.jl`.

using Test
using Lava
using LLVM

const IR_WORKGROUP_COMPONENT_ACCESS = """
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-G1-n8:16:32:64"
target triple = "spirv64-unknown-unknown-unknown"

@tile = internal addrspace(3) global [64 x <4 x half>] undef, align 16
@__spirv_BuiltInLocalInvocationId = external addrspace(7) global <3 x i32>

define void @main() {
entry:
  %id = load <3 x i32>, ptr addrspace(7) @__spirv_BuiltInLocalInvocationId, align 16
  %x = extractelement <3 x i32> %id, i64 0
  %i = zext i32 %x to i64
  %vector = shl i64 %i, 2
  %whole = getelementptr half, ptr addrspace(3) @tile, i64 %vector
  %words = load <2 x i32>, ptr addrspace(3) %whole, align 8
  %odd = add i64 %vector, 3
  %span = getelementptr half, ptr addrspace(3) @tile, i64 %odd
  %word = load i32, ptr addrspace(3) %span, align 2
  %quad = load <4 x i32>, ptr addrspace(3) %whole, align 16
  %bits = load i16, ptr addrspace(3) %span, align 2
  %next = add i64 %vector, 128
  %dest = getelementptr half, ptr addrspace(3) @tile, i64 %next
  store <2 x i32> %words, ptr addrspace(3) %dest, align 8
  %shifted = add i64 %next, 1
  %into = getelementptr half, ptr addrspace(3) @tile, i64 %shifted
  store i32 %word, ptr addrspace(3) %into, align 2
  %far = add i64 %next, 64
  %wide = getelementptr half, ptr addrspace(3) @tile, i64 %far
  store <4 x i32> %quad, ptr addrspace(3) %wide, align 16
  store i16 %bits, ptr addrspace(3) %span, align 2
  ret void
}
"""

@testset "workgroup vector components accessed as other types" begin
    LLVM.Context() do _
        mod = parse(LLVM.Module, IR_WORKGROUP_COMPONENT_ACCESS)
        bytes, _ = Lava.emit_spirv_from_llvm(mod, "main", (64, 1, 1))
        @test Lava.validate_spirv(bytes) === nothing
        dis = Lava.disassemble_spirv(bytes)
        # The aligned two-word access reads and writes the whole vector.
        @test occursin(r"OpLoad %v4half %\w+ Aligned", dis)
        @test occursin(r"OpBitcast %v2uint", dis)
        @test occursin(r"OpBitcast %v4half", dis)
        # A word at component 3 spans two vectors: two halves, rebuilt.
        @test occursin(r"OpCompositeConstruct %v2half", dis)
        # Eight halves are four words, each two halves.
        @test occursin(r"OpCompositeConstruct %v4uint", dis)
        # No access through a component pointer has another type.
        @test !occursin(r"OpLoad %(v2uint|uint|v4uint|ushort) %\w+ Aligned\|NonPrivatePointer 2", dis)
    end
end

const IR_WORKGROUP_VECTOR_BYTE_STORE = """
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-G1-n8:16:32:64"
target triple = "spirv64-unknown-unknown-unknown"

@tile = internal addrspace(3) global [16 x <4 x float>] undef, align 16
@__spirv_BuiltInLocalInvocationId = external addrspace(7) global <3 x i32>

define void @main() {
entry:
  %id = load <3 x i32>, ptr addrspace(7) @__spirv_BuiltInLocalInvocationId, align 16
  %x = extractelement <3 x i32> %id, i64 0
  %i = zext i32 %x to i64
  %byte = shl i64 %i, 2
  %dest = getelementptr i8, ptr addrspace(3) @tile, i64 %byte
  store float 1.0, ptr addrspace(3) %dest, align 4
  ret void
}
"""

@testset "dynamic workgroup byte offsets retain the vector component" begin
    chained = replace(IR_WORKGROUP_VECTOR_BYTE_STORE,
        "  %dest = getelementptr i8, ptr addrspace(3) @tile, i64 %byte" => """
          %vector = getelementptr <4 x float>, ptr addrspace(3) @tile, i64 1
          %dest = getelementptr i8, ptr addrspace(3) %vector, i64 %byte
        """)
    masked = replace(chained, "shl i64 %i, 2" => "and i64 %i, -4")
    byte_array = replace(IR_WORKGROUP_VECTOR_BYTE_STORE,
        "getelementptr i8, ptr addrspace(3) @tile, i64 %byte" =>
        "getelementptr [4 x i8], ptr addrspace(3) @tile, i64 %i")
    for ir in (IR_WORKGROUP_VECTOR_BYTE_STORE, chained, masked, byte_array)
        LLVM.Context() do _
            mod = parse(LLVM.Module, ir)
            bytes, _ = Lava.emit_spirv_from_llvm(mod, "main", (64, 1, 1))
            @test Lava.validate_spirv(bytes) === nothing
            dis = Lava.disassemble_spirv(bytes)
            component = match(r"(%\w+) = OpUMod\b[^\n]*", dis)
            @test component !== nothing && occursin(Regex("OpAccessChain %_ptr_Workgroup_float [^\\n]* " * component[1] * "\\b"), dis)
        end
    end
end
