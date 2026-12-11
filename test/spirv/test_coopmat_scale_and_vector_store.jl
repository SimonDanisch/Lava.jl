# Tier 1: two cooperative-matrix lowerings a GEMM epilogue and its staging use.
#
# `coopmat_mul(m, α)` scales every component by a uniform scalar. It lowers to
# `OpMatrixTimesScalar`, which `SPV_KHR_cooperative_matrix` allows on a
# cooperative matrix, so the matrix is never spilled for a per-component loop.
#
# A matrix stored into a `@localmem` array of VECTORS (`f16vec4`, `uvec4`) is an
# `OpCooperativeMatrixStoreKHR` through a pointer to the vector, the mirror of the
# vector loads `mul_mm.comp` stages through. Before, the store accepted only the
# matrix's own component type.

using Test
import Shaders
if !@isdefined(SPIRVTestUtils)
    include(joinpath(@__DIR__, "..", "spirv_test_utils.jl"))
end
import .SPIRVTestUtils: check, check_not, check_regex, compile_and_disasm

const ScaleAcc = Shaders.CoopMatrix{Float32,16,16,Shaders.Accumulator,Shaders.SubgroupScope}
const HalfAcc = Shaders.CoopMatrix{Float16,16,16,Shaders.Accumulator,Shaders.SubgroupScope}

@testset "Cooperative matrix times a scalar" begin
    function scaled_tile(C, alpha::Float32)
        pc = Lava.lava_alloc_shared(Float32, Val(256))
        sc = Lava.LavaSharedArray{Float32}(pc, 256)
        lid = Lava.lava_local_invocation_id_x()
        @inbounds sc[lid] = Float32(lid)
        Lava.lava_workgroup_barrier()
        c = Shaders.coopmat_mul(ScaleAcc(sc, 1, 16), alpha)
        copyto!(sc, 1, 16, c)
        Lava.lava_workgroup_barrier()
        @inbounds C[lid] = sc[lid]
        return nothing
    end
    d, _ = compile_and_disasm(scaled_tile, Tuple{Lava.LavaDeviceArray{Float32,1}, Float32})
    check(d, "OpMatrixTimesScalar")
    check_not(d, "OpCooperativeMatrixLengthKHR")
end

@testset "Cooperative matrix stored into vector workgroup memory" begin
    function vector_store(C)
        pa = Lava.lava_alloc_shared(Float16, Val(256))
        sa = Lava.LavaSharedArray{Float16}(pa, 256)
        pv = Lava.lava_alloc_shared(NTuple{4,VecElement{Float16}}, Val(64))
        sv = Lava.LavaSharedArray{NTuple{4,VecElement{Float16}}}(pv, 64)
        lid = Lava.lava_local_invocation_id_x()
        @inbounds sa[lid] = Float16(lid)
        Lava.lava_workgroup_barrier()
        copyto!(sv, 1, 4, HalfAcc(sa, 1, 16))
        Lava.lava_workgroup_barrier()
        @inbounds C[lid] = sv[1][1].value
        return nothing
    end
    d, _ = compile_and_disasm(vector_store, Tuple{Lava.LavaDeviceArray{Float16,1}})
    check(d, "OpCooperativeMatrixStoreKHR")
    check_regex(d, "OpTypePointer Workgroup %v4half")
end
