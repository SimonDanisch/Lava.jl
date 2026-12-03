using Test, Lava
if !@isdefined(SPIRVTestUtils)
    include(joinpath(@__DIR__, "..", "spirv_test_utils.jl"))
end
import .SPIRVTestUtils: compile_and_disasm
include(joinpath(@__DIR__, "..", "fixtures", "memory_kernels.jl"))

@testset "Device array pointer representations" begin
    bda = Ptr{UInt32}(UInt(0x100))
    heap = Lava.HeapPtr{UInt32}(0x100, 2)
    for (array, ptr, byteptr) in (
        (Lava.LavaDeviceArray(bda, (2, 3)), bda, Ptr{UInt8}(bda)),
        (Lava.HeapDeviceArray(heap, (2, 3)), heap, Lava.HeapPtr{UInt8}(0x100, 2)),
    )
        @test isbitstype(typeof(array))
        @test fieldoffset(typeof(array), 2) == sizeof(ptr)
        @test pointer(array, 2) === ptr + 4
        bytes = @inferred reinterpret(UInt8, array)
        @test size(bytes) == (8, 3)
        @test pointer(bytes) === byteptr
    end
end

@testset "Memory copies and aggregate indexing" begin
    byte_array = Lava.LavaDeviceArray{UInt8,1}
    for overlap in (Val(false), Val(true))
        d, _ = compile_and_disasm(memory_copy_bytes!,
            Tuple{byte_array,byte_array,Int32,Int32,typeof(overlap)}; workgroup_size=(1,1,1))
        @test occursin("OpLoad", d)
        @test occursin("OpStore", d)
        @test occursin(r"OpStore [^\n]+ Aligned(?:\|\w+)* 1\b", d)
    end
    for stride in (Val(1), Val(2), Val(4), Val(8))
        d, _ = compile_and_disasm(memory_fill_bytes!,
            Tuple{byte_array,Int32,UInt8,UInt64,typeof(stride)}; workgroup_size=(1,1,1))
        @test occursin("OpLoopMerge", d)
        @test occursin(r"OpStore [^\n]+ Aligned(?:\|\w+)* 1\b", d)
        @test !occursin(r"OpStore [^\n]+ Aligned(?:\|\w+)* [248]\b", d)
    end
    d, _ = compile_and_disasm(memory_fill_fixed!, Tuple{byte_array,Int32,UInt8}; workgroup_size=(1,1,1))
    @test occursin(r"OpStore [^\n]+ Aligned(?:\|\w+)* 1\b", d)
    @test !occursin(r"OpStore [^\n]+ Aligned(?:\|\w+)* [248]\b", d)

    words = Lava.LavaDeviceArray{UInt16,1}
    selectors = Lava.LavaDeviceArray{UInt8,1}
    d, _ = compile_and_disasm(memory_private_records!, Tuple{words,words,selectors,selectors};
                              workgroup_size=(8,1,1))
    @test occursin(r"OpAccessChain %_ptr_Function_", d)

    records = Lava.LavaDeviceArray{NTuple{3,UInt32},1}
    d, _ = compile_and_disasm(memory_workgroup_records!, Tuple{records,records}; workgroup_size=(8,1,1))
    @test occursin("OpControlBarrier", d)
    @test occursin(r"OpAccessChain %_ptr_Workgroup_", d)
end
