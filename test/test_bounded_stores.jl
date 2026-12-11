# `Shaders.bounded_store!` is one call until after structurization, then a selection.
#
# SPIR-V has no predicated store, so a bounds-checked store is an `OpStore` inside a
# selection. Written as a branch in Julia, each one is a block pair StructurizeCFG takes
# in; a GEMM edge tile has hundreds (MantleBLAS's guarded epilogue, one per output
# access). Lava keeps the store a call (`_lava_bounded_store_*`) through optimization and
# structurization and `lower_bounded_stores!` makes the selection afterwards, the block
# that follows the store its merge. The dead-invocation guard (`stopdeadinvocations!`)
# would split the block around the call as around any store; the store's own predicate
# takes the guard instead, as an offset past every limit.
#
# Not a GPU test: the passes, emission and spirv-val. The device half (values, stores
# past the limit dropped) is Mantle's `test/test_bounded_memory.jl`, on every backend.

using Test
using Lava
using LLVM
import Shaders
import KernelInterface as KI

const _IR_BOUNDED_STORES = """
declare void @_lava_bounded_store_float_i32(i64, i32, i32, float, i32)
@__spirv_BuiltInLocalInvocationIndex = external addrspace(7) global i32

define void @main() {
entry:
  %x = load i32, ptr addrspace(7) @__spirv_BuiltInLocalInvocationIndex, align 4
  %o = shl i32 %x, 2
  %f = uitofp i32 %x to float
  call void @_lava_bounded_store_float_i32(i64 4096, i32 %o, i32 100, float %f, i32 4)
  %o2 = add i32 %o, 256
  call void @_lava_bounded_store_float_i32(i64 4096, i32 %o2, i32 100, float %f, i32 4)
  br label %exit
exit:
  ret void
}
"""

# A throw before a barrier: the rerouted invocation runs on to the barrier, and every
# effect after it is conditional on not having thrown.
const _IR_THROW_THEN_BOUNDED_STORE = """
declare void @llvm.spv.group.memory.barrier.with.group.sync()
declare void @_lava_bounded_store_float_i32(i64, i32, i32, float, i32)

define void @kernel(i1 %c, i32 %o, ptr addrspace(3) %p) {
entry:
  br i1 %c, label %work, label %bail
work:
  call void @llvm.spv.group.memory.barrier.with.group.sync()
  store i32 1, ptr addrspace(3) %p
  call void @_lava_bounded_store_float_i32(i64 4096, i32 %o, i32 100, float 1.0, i32 4)
  br label %done
bail:
  br label %done
done:
  ret void
}
"""

function bounded_store_kernel(out, n::Int32)
    i = (KI.get_local_id().x - 1) % Int32
    Shaders.bounded_store!(pointer(out), (i % UInt32) * UInt32(4), (n % UInt32) * UInt32(4), Float32(i))
    Shaders.bounded_store!(pointer(out), ((i + Int32(64)) % UInt32) * UInt32(4), (n % UInt32) * UInt32(4), 2f0 * Float32(i))
    return nothing
end

function heap_bounded_kernel!(dst, src)
    i = Lava.lava_global_invocation_id_x() % UInt32
    v = Shaders.bounded_load(Float32, pointer(src), i * UInt32(4), UInt32(64))
    Shaders.bounded_store!(pointer(dst), ifelse(i < UInt32(5), i * UInt32(4), typemax(UInt32)), UInt32(32), v)
    return nothing
end

@testset "bounded stores" begin
    @testset "each becomes a selection around its store" begin
        LLVM.Context() do ctx
            mod = parse(LLVM.Module, _IR_BOUNDED_STORES)
            Lava.lower_bounded_stores!(mod)
            ir = string(mod)
            @test !occursin("_lava_bounded_store", ir)
            @test length(collect(eachmatch(r"icmp ult i32", ir))) == 2
            @test length(collect(eachmatch(r"store float %f, ptr addrspace\(1\) %\S+, align 4", ir))) == 2
            @test LLVM.verify(mod) === nothing
            bytes, _ = Lava.emit_spirv_from_llvm(mod, "main", (64, 1, 1))
            @test Lava.validate_spirv(bytes) === nothing
        end
    end
    @testset "the dead-invocation guard folds into the store's offset" begin
        LLVM.Context() do ctx
            mod = parse(LLVM.Module, _IR_THROW_THEN_BOUNDED_STORE)
            f = mod.functions["kernel"]
            @test Lava.fix_barrier_skipping_paths!(f)
            call = only(i for b in f.blocks for i in b.instructions if Lava.bounded_store_call(i))
            offset = LLVM.arguments(call)[2]
            @test offset isa LLVM.SelectInst                   # threw ? typemax : %o
            @test LLVM.operands(offset)[2] == LLVM.ConstantInt(LLVM.Int32Type(), -1)
            # The plain store is split around; the bounded store's block is not.
            @test count(b -> endswith(b.name, ".effect"), f.blocks) == 1
            @test LLVM.verify(mod) === nothing
        end
    end
    @testset "a kernel's bounded stores reach structurization as calls" begin
        mktempdir() do dir
            tt = Tuple{Lava.LavaDeviceArray{Float32,1},Int32}
            job = Lava.lava_kernel_job(bounded_store_kernel, tt; workgroup_size = (64, 1, 1))
            kernel = withenv("LAVA_DEBUG_PASSES" => "1", "LAVA_DEBUG_DIR" => dir) do
                Lava.lava_compile_gpu_from_job(job)
            end
            pre = read(joinpath(dir, "lava_ir_3_pre_structurize.ll"), String)
            @test length(collect(eachmatch(r"call void @_lava_bounded_store_float_i32", pre))) == 2
            @test !occursin(r"br i1", pre)
            @test Lava.validate_spirv(kernel.spirv_bytes) === nothing
        end
    end
    @testset "a WebGPU heap pointer takes Shaders' definitions" begin
        args = Tuple{Lava.HeapDeviceArray{Float32,1},Lava.HeapDeviceArray{Float32,1}}
        kernel = Lava.lava_compile_gpu(heap_bounded_kernel!, args; features = Lava.TargetFeatures(webgpu = true))
        @test Lava.validate_spirv(kernel.spirv_bytes) === nothing
    end
end
