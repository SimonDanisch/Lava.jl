# The push-constant block is `{ i64 }`, the argument buffer's address: the layout of every
# one-word struct in a kernel, as a `Base.Fix2(+, x::Int64)`. The emitter shares one
# OpTypeStruct among structs of the same members, so the block's `Block` and member offset
# landed on such a struct too. Once kernels read their arguments in place (Lava 0.1.1), an
# argument's struct is a PhysicalStorageBuffer pointee, itself a `Block`, and one holding
# that struct nests the push block: spirv-val refused DNNKernels' elementwise kernel
# (`denseew!`, whose function is the `Fix2`) with "A Block or BufferBlock cannot be nested
# within another Block or BufferBlock". The block is a named LLVM struct now, and the
# emitter gives a named struct a type of its own.

using Test, Lava
if !@isdefined(SPIRVTestUtils)
    include(joinpath(@__DIR__, "spirv_test_utils.jl"))
end
import .SPIRVTestUtils: compile_and_disasm

function push_block_fix_kernel!(out, ops, f, n::Int32)
    i = Lava.lava_global_invocation_id_x() + UInt32(1)
    i <= n && (@inbounds out[i] = f(ops[1][i]))
    return nothing
end

@testset "the push block is a struct of its own" begin
    T = Tuple{Lava.LavaDeviceArray{Int64,1}, Tuple{Lava.LavaDeviceArray{Int64,1}},
              Base.Fix2{typeof(+),Int64}, Int32}
    d, _ = compile_and_disasm(push_block_fix_kernel!, T)   # validates
    push = match(r"OpTypePointer PushConstant (%\w+)\n", d)[1]
    # No struct holds the push block ...
    @test !occursin(Regex("OpTypeStruct[^\\n]* $push(\\s|\$)"), d)
    # ... while the argument holds a one-word struct, the `Fix2`, of its own.
    words = [m[1] for m in eachmatch(r"(%\w+) = OpTypeStruct %ulong\n", d) if m[1] != push]
    @test any(w -> occursin(Regex("= OpTypeStruct $w\\n"), d), words)
end
