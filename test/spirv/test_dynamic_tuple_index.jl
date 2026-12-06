# Tier 1: a run-time index into a tuple whose elements wrap a device array.
#
# A KernelAbstractions kernel that reads `ml[l][T]` from a tuple of device arrays
# steps the tuple `[N x [1 x {ptr, [1 x i64]}]]` in bytes, `(l - 1) * 16`.
# BiotSavartBCs' FMM kernel reads its multigrid levels this way. The tuple was
# copied to the stack once, where the emitter had to map the offset back onto the
# type (array index `l - 1`, then index 0 of the `[1 x ...]` around each array);
# the entry wrapper reads arguments in place now, and the read is an address in
# the argument's bytes.
#
# A plain `NTuple{N,LavaDeviceArray}` is `[N x {ptr, [1 x i64]}]` and never had
# the wrapper; a tuple of one-element tuples has it, so that is what this
# compiles. The values are checked on a device in Mantle's
# `test_dynamic_tuple_getindex.jl`, whose four kernels (read, read without
# `@inbounds`, store, read + write) are each compiled here.

using Test
if !@isdefined(SPIRVTestUtils)
    include(joinpath(@__DIR__, "..", "spirv_test_utils.jl"))
end
import .SPIRVTestUtils: check, check_not, compile_and_disasm

function wrapped_level_read!(out, idx, ml)
    i = Lava.lava_global_invocation_id_x()
    (l, T) = @inbounds idx[i]
    @inbounds out[i] = ml[l][1][T]
    return nothing
end

function wrapped_level_store!(ml, idx, vals)
    i = Lava.lava_global_invocation_id_x()
    (l, T) = @inbounds idx[i]
    @inbounds ml[l][1][T] = vals[i]
    return nothing
end

# Without `@inbounds`: the checked tuple getindex, with its bounds branch.
function wrapped_level_read_checked!(out, idx, ml)
    i = Lava.lava_global_invocation_id_x()
    (l, T) = idx[i]
    out[i] = ml[l][1][T]
    return nothing
end

function wrapped_level_readwrite!(ml, idx)
    i = Lava.lava_global_invocation_id_x()
    (l, T) = @inbounds idx[i]
    @inbounds ml[l][1][T] = ml[l][1][T] + 1f0
    return nothing
end

const WRAPPED_LEVELS = NTuple{7,Tuple{Lava.LavaDeviceArray{Float32,1}}}
const LEVEL_INDEX = Lava.LavaDeviceArray{Tuple{Int64,Int64},1}

@testset "dynamic index into a tuple of wrapped arrays" begin
    @testset "read validates" begin
        d, _ = compile_and_disasm(wrapped_level_read!,
                                  Tuple{Lava.LavaDeviceArray{Float32,1}, LEVEL_INDEX, WRAPPED_LEVELS})
        # In place, no copy on the stack (`compile_and_disasm` validates the read).
        check_not(d, "Function\n")
        check(d, "OpLoad %float")
    end
    @testset "store validates" begin
        d, _ = compile_and_disasm(wrapped_level_store!,
                                  Tuple{WRAPPED_LEVELS, LEVEL_INDEX, Lava.LavaDeviceArray{Float32,1}})
        check(d, "OpStore")
    end
    @testset "checked read validates" begin
        d, _ = compile_and_disasm(wrapped_level_read_checked!,
                                  Tuple{Lava.LavaDeviceArray{Float32,1}, LEVEL_INDEX, WRAPPED_LEVELS})
        check_not(d, "Function\n")
        check(d, "OpLoad %float")
    end
    @testset "read + write validates" begin
        d, _ = compile_and_disasm(wrapped_level_readwrite!, Tuple{WRAPPED_LEVELS, LEVEL_INDEX})
        check_not(d, "Function\n")
        check(d, "OpLoad %float")
        check(d, "OpStore")
    end
end
