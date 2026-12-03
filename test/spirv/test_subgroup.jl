using Test, Lava
import KernelInterface
if !@isdefined(SPIRVTestUtils)
    include(joinpath(@__DIR__, "..", "spirv_test_utils.jl"))
end
import .SPIRVTestUtils: compile_and_disasm

function subgroup_collectives!(out, ints, floats)
    i = Int(KernelInterface.get_global_id().x)
    lane = KernelInterface.get_sub_group_local_id()
    @inbounds begin
        x = ints[i]
        y = floats[i]
        out[i] = KernelInterface.sub_group_reduce(+, y) +
            KernelInterface.shfl(y, lane) + KernelInterface.shfl_down(y, 1) +
            Lava.subgroup_shuffle_up(y, 1) + Lava.subgroup_shuffle_xor(y, 1) +
            Lava.subgroup_rotate(y, 1) + Lava.subgroup_broadcast(y, 0) +
            Lava.subgroup_broadcast_first(y) +
            Lava.subgroup_inclusive_scan_add(y) + Lava.subgroup_exclusive_scan_add(y) +
            Lava.subgroup_min(x) + Lava.subgroup_max(reinterpret(UInt32, x)) +
            count_ones(KernelInterface.sub_group_ballot(x > 0)) +
            Lava.subgroup_elect() + Lava.subgroup_all(x > 0) + Lava.subgroup_any(x > 0)
    end
    return nothing
end

@testset "Subgroup collectives" begin
    tf = Lava.LavaDeviceArray{Float32,1}
    ti = Lava.LavaDeviceArray{Int32,1}
    d, _ = compile_and_disasm(subgroup_collectives!, Tuple{tf,ti,tf})
    for op in ("Shuffle", "ShuffleDown", "ShuffleUp", "ShuffleXor", "RotateKHR",
               "Broadcast", "BroadcastFirst", "Ballot", "Elect", "All", "Any")
        @test occursin("OpGroupNonUniform$op ", d)
    end
    for mode in ("Reduce", "InclusiveScan", "ExclusiveScan")
        @test occursin(Regex("OpGroupNonUniformFAdd [^\\n]+ $mode "), d)
    end
    @test occursin(r"OpGroupNonUniformSMin [^\n]+ Reduce ", d)
    @test occursin(r"OpGroupNonUniformUMax [^\n]+ Reduce ", d)
    @test occursin("OpSelect", d) # The portable down-shuffle preserves out-of-range lanes.
    @test occursin("SPV_KHR_subgroup_rotate", d)
end
