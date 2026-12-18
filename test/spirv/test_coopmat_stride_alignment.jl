# Tier 1: a constant cooperative-matrix stride the Vulkan spec forbids does not compile.
#
# VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986: a load's or store's stride in bytes is
# a multiple of the lesser of 16 and a row's (row-major) or column's size. NVIDIA stored a
# row-major 16x16 fp32 accumulator at a 33-float stride wrong, AMD right.

using Test
import Shaders
if !@isdefined(SPIRVTestUtils)
    include(joinpath(@__DIR__, "..", "spirv_test_utils.jl"))
end
import .SPIRVTestUtils: check, compile_and_disasm

const StrideAcc = Shaders.CoopMatrix{Float32,16,16,Shaders.Accumulator,Shaders.SubgroupScope}

function strided_store(C, ::Val{S}, ::Val{R}) where {S,R}
    pc = Lava.lava_alloc_shared(Float32, Val(16 * 40))
    sc = Lava.LavaSharedArray{Float32}(pc, 16 * 40)
    lid = Lava.lava_local_invocation_id_x()
    copyto!(sc, 1, Int32(S), Shaders.coopmat_zero(StrideAcc), Val(R))
    Lava.lava_workgroup_barrier()
    @inbounds C[lid] = sc[lid]
    return nothing
end

function strided_load(C, ::Val{S}) where {S}
    pc = Lava.lava_alloc_shared(Float32, Val(16 * 40))
    sc = Lava.LavaSharedArray{Float32}(pc, 16 * 40)
    lid = Lava.lava_local_invocation_id_x()
    @inbounds sc[lid] = Float32(lid)
    Lava.lava_workgroup_barrier()
    copyto!(sc, 1, Int32(16), StrideAcc(sc, 1, Int32(S)))
    Lava.lava_workgroup_barrier()
    @inbounds C[lid] = sc[lid]
    return nothing
end

@testset "cooperative-matrix strides are multiples of 16 bytes or a row" begin
    tt(S, R...) = Tuple{Lava.LavaDeviceArray{Float32,1},Val{S},(Val{r} for r in R)...}
    for S in (16, 20, 32, 36)
        d, _ = compile_and_disasm(strided_store, tt(S, true))
        check(d, "OpCooperativeMatrixStoreKHR")
    end
    @test_throws "08986" compile_and_disasm(strided_store, tt(33, true))
    @test_throws "08986" compile_and_disasm(strided_store, tt(18, false))
    @test_throws "08986" compile_and_disasm(strided_load, tt(17))
    d, _ = compile_and_disasm(strided_load, tt(24))
    check(d, "OpCooperativeMatrixLoadKHR")
end
