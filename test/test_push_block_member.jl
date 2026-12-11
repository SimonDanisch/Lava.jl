# The push-constant block (the argument buffer's address, and the exception flag's in a
# kernel that can throw) is decorated `Block`, and a `Block` cannot be a member of another
# struct. The emitter keys SPIR-V types on LLVM types, and the block was the literal
# `{ i64 }`: the same type as every one-word struct of the kernel. Since the entry wrapper
# reads arguments in place, an argument's type reaches the emitter whole, and a
# `Base.Fix2{typeof(-),Int64}` is `{ { i64 } }`, so spirv-val rejected the module ("A Block
# or BufferBlock cannot be nested within another Block or BufferBlock"). DNNKernels'
# `denseew!` takes one, so no model built on Vulkan.

using Test, Lava
if !@isdefined(SPIRVTestUtils)
    include(joinpath(@__DIR__, "spirv_test_utils.jl"))
end
import .SPIRVTestUtils: compile_and_disasm

function push_block_apply!(out, x, f, n::Int32)
    i = Lava.lava_global_invocation_id_x()
    i <= n || return
    @inbounds out[i] = f(x[i])
    return
end

# The same with a throw: its push block has the exception flag's word too, `{ i64, i64 }`,
# the shape of the `UnitRange{Int64}` the argument holds.
push_block_range_offset(i::Int64, bounds::UnitRange{Int64}) = i + first(bounds) + last(bounds)

function push_block_throw!(out, f, n::Int32)
    i = Lava.lava_global_invocation_id_x()
    i <= n || error("index out of range")
    @inbounds out[i] = f(Int64(i))
    return
end

"""The push-constant block's struct id in disassembly `d`, and every struct's member ids."""
function pushblock_and_members(d::AbstractString)
    pointer = match(r"= OpVariable (%\S+) PushConstant", d).captures[1]
    block = match(Regex("$(pointer) = OpTypePointer PushConstant (%\\S+)"), d).captures[1]
    members = [split(m.captures[1]) for m in eachmatch(r"= OpTypeStruct ([^\n]*)", d)]
    return block, members
end

@testset "push-constant block is no argument's member" begin
    V = Lava.LavaDeviceArray{Int64,1}
    d, _ = compile_and_disasm(push_block_apply!, Tuple{V, V, Base.Fix2{typeof(-),Int64}, Int32})
    block, members = pushblock_and_members(d)
    @test !any(m -> block in m, members)

    F = Base.Fix2{typeof(push_block_range_offset),UnitRange{Int64}}
    d, _ = compile_and_disasm(push_block_throw!, Tuple{V,F,Int32})
    block, members = pushblock_and_members(d)
    @test occursin("OpMemberDecorate $block 1 Offset 8", d)    # the exception flag's word
    @test !any(m -> block in m, members)
end
