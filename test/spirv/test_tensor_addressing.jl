using Test, Lava
if !@isdefined(SPIRVTestUtils)
    include(joinpath(@__DIR__, "..", "spirv_test_utils.jl"))
end
import .SPIRVTestUtils: compile_and_disasm

function tensor_tile_copy!(dest::UInt64, src::UInt64, rows::Int32, stride::Int32,
                           ::Val{TRANSPOSE}) where {TRANSPOSE}
    tile = Int32(16)
    offset = (Int32(0), Int32(0))
    layout = Lava.tensor_layout(Val(2), Val(Lava.TENSOR_CLAMP_CONSTANT))
    layout = Lava.tensor_setdim(layout, (rows, tile))
    layout = Lava.tensor_setstride(layout, (stride, Int32(1)))
    layout = Lava.tensor_setclampvalue(layout, Lava.tensor_clampbits(1.0f0, Float32))
    layout = Lava.tensor_slice(layout, offset, (tile, tile))
    initial = zero(Lava.CoopMatrix{Float32,16,16,Lava.Accumulator,Lava.SubgroupScope})
    if TRANSPOSE
        view = Lava.tensor_view(Val(2), Val((1, 0)))
        matrix = Lava.tensor_load(initial, src, layout, view)
        Lava.tensor_store(matrix, dest, layout, view)
    else
        matrix = Lava.tensor_load(initial, src, layout)
        Lava.tensor_store(matrix, dest, layout)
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
