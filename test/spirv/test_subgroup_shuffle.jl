using Test, Lava
import KernelInterface as KI

@isdefined(SPIRVTestUtils) || include(joinpath(@__DIR__, "..", "spirv_test_utils.jl"))
import .SPIRVTestUtils: check_count, compile_and_disasm

@testset "Native subgroup XOR shuffle" begin
    function shuffle_xor!(output, input)
        i = KI.get_local_id().x
        @inbounds output[i] = KI.shfl_xor(input[i], Int32(1))
        return nothing
    end

    @testset "$T" for T in Lava.KI_SHFL_TYPES
        arraytype = Lava.LavaDeviceArray{T,1}
        listing, _ = compile_and_disasm(shuffle_xor!, Tuple{arraytype,arraytype})
        check_count(listing, "OpGroupNonUniformShuffleXor", 1)
    end
end
