using Lava, Test
import KernelInterface as KI

function packed_heap_copy!(dst, src)
    i = KI.get_global_id().x
    @inbounds dst[i] = src[i]
    return nothing
end

function packed_heap_copy_with_subword_store!(dst, src, halves)
    i = KI.get_global_id().x
    @inbounds begin
        dst[i] = src[i]
        halves[i] = Float16(2)
    end
    return nothing
end

@testset "WGSL selects a heap once for adjacent word loads" begin
    packed = Lava.HeapDeviceArray{NTuple{4,VecElement{UInt32}},1}
    halves = Lava.HeapDeviceArray{Float16,1}
    function source(f, args; heaps = 4)
        gpu = Lava.lava_compile_gpu(f, args; workgroup_size = (64, 1, 1),
                                    features = Lava.TargetFeatures(webgpu = true))
        Lava.spirv_to_wgsl(reinterpret(UInt32, gpu.spirv_bytes); heaps)
    end
    wgsl = source(packed_heap_copy!, Tuple{packed,packed})
    @test count("lava_heap_load4(", wgsl) == 2  # Definition and one call.
    @test !occursin("lava_heap_load(", wgsl)
    @test occursin("var<storage, read_write> lava_heap0: array<u32>", wgsl)
    @test occursin("if (h <= 1u)", wgsl)
    @test occursin("switch h", source(packed_heap_copy!, Tuple{packed,packed}; heaps = 3))

    atomic = source(packed_heap_copy_with_subword_store!, Tuple{packed,packed,halves})
    @test !occursin("lava_heap_load4(", atomic)
    @test occursin("atomicLoad(", atomic)
    @test occursin("array<atomic<u32>>", atomic)
end
