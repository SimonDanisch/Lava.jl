using Test, Lava
import Shaders
if !@isdefined(SPIRVTestUtils)
    include(joinpath(@__DIR__, "..", "spirv_test_utils.jl"))
end
import .SPIRVTestUtils: compile_and_disasm

function tensor_tile_copy!(dest::UInt64, src::UInt64, rows::Int32, stride::Int32,
                           ::Val{TRANSPOSE}) where {TRANSPOSE}
    tile = Int32(16)
    offset = (Int32(0), Int32(0))
    layout = Shaders.tensor_layout(Val(2), Val(Shaders.TENSOR_CLAMP_CONSTANT))
    layout = Shaders.tensor_setdim(layout, (rows, tile))
    layout = Shaders.tensor_setstride(layout, (stride, Int32(1)))
    layout = Shaders.tensor_setclampvalue(layout, Shaders.tensor_clampbits(1.0f0, Float32))
    layout = Shaders.tensor_slice(layout, offset, (tile, tile))
    initial = zero(Shaders.CoopMatrix{Float32,16,16,Shaders.Accumulator,Shaders.SubgroupScope})
    if TRANSPOSE
        view = Shaders.tensor_view(Val(2), Val((1, 0)))
        matrix = Shaders.tensor_load(initial, src, layout, view)
        Shaders.tensor_store(matrix, dest, layout, view)
    else
        matrix = Shaders.tensor_load(initial, src, layout)
        Shaders.tensor_store(matrix, dest, layout)
    end
    return nothing
end

@testset "Tensor-addressed cooperative matrix copy" begin
    d, _ = compile_and_disasm(tensor_tile_copy!, Tuple{UInt64,UInt64,Int32,Int32,Val{false}})
    for op in ("CreateTensorLayoutNV", "TensorLayoutSetDimensionNV", "TensorLayoutSetStrideNV",
               "TensorLayoutSetClampValueNV", "TensorLayoutSliceNV")
        @test occursin("Op$op ", d)
    end
    @test occursin(r"OpCooperativeMatrixLoadTensorNV [^\n]+ Aligned 4 None", d)
    @test occursin(r"OpCooperativeMatrixStoreTensorNV [^\n]+ Aligned 4 None", d)
    @test occursin("SPV_NV_tensor_addressing", d)
    @test occursin("SPV_NV_cooperative_matrix2", d)

    v, _ = compile_and_disasm(tensor_tile_copy!, Tuple{UInt64,UInt64,Int32,Int32,Val{true}})
    @test occursin("OpCreateTensorViewNV", v)
    @test occursin(r"OpCooperativeMatrixLoadTensorNV [^\n]+ Aligned 4 TensorView %", v)
    @test occursin(r"OpCooperativeMatrixStoreTensorNV [^\n]+ Aligned 4 TensorView %", v)
end
