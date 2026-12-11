using Lava, Test
import KernelInterface
import Shaders: AcceleratedMatrix, MatrixA, MatrixB, Accumulator

function packed_subgroup_matrix!(out)
    i = KernelInterface.get_local_id().x
    Packed = NTuple{4,VecElement{UInt32}}
    a = KernelInterface.localmemory(Packed, Val((32,)))
    b = KernelInterface.localmemory(Packed, Val((32,)))
    c = KernelInterface.localmemory(Float32, Val((256,)))
    if i <= 32
        @inbounds a[i] = ntuple(_ -> VecElement(0x3c003c00), Val(4))
        @inbounds b[i] = ntuple(_ -> VecElement(0x40004000), Val(4))
    end
    KernelInterface.barrier(KernelInterface.LOCAL_MEM_FENCE)
    x = AcceleratedMatrix{Float16,16,16,MatrixA}(a, 1, 2, Val(true))
    y = AcceleratedMatrix{Float16,16,16,MatrixB}(b, 1, 2, Val(true))
    z = muladd(x, y, zero(AcceleratedMatrix{Float32,16,16,Accumulator}))
    vote = KernelInterface.sub_group_any(i <= 32)
    KernelInterface.barrier(KernelInterface.LOCAL_MEM_FENCE)
    if vote
        copyto!(c, 1, 16, z)
        KernelInterface.barrier(KernelInterface.LOCAL_MEM_FENCE)
        @inbounds out[i] = c[i]
    end
    return nothing
end

@testset "WGSL cooperative matrices in a shared memory arena" begin
    args = Tuple{Lava.HeapDeviceArray{Float32,1}}
    gpu = Lava.lava_compile_gpu(packed_subgroup_matrix!, args; workgroup_size = (64, 1, 1),
                                features = Lava.TargetFeatures(webgpu = true))
    wgsl = Lava.spirv_to_wgsl(reinterpret(UInt32, gpu.spirv_bytes))
    @test occursin("enable chromium_experimental_subgroup_matrix;", wgsl)
    @test count("array<f16, 256>", wgsl) == 2
    @test occursin("array<f32, 256>", wgsl)
    @test count("subgroupMatrixLoad<", wgsl) == 2
    @test occursin("subgroupMatrixMultiplyAccumulate(", wgsl)
    @test occursin("subgroupMatrixStore(", wgsl)
    @test occursin("subgroup_size != 64u", wgsl)
    @test occursin("subgroupAny(", wgsl)
    @test occursin("workgroupUniformLoad(&lava_uload", wgsl)
    @test count("workgroupBarrier();", wgsl) == 2
end

function staged_matrix_subgroup_offsets!(out)
    i = KernelInterface.get_local_id().x
    group = KernelInterface.get_sub_group_id()
    scratch = KernelInterface.localmemory(Float32, Val((512,)))
    fragment = zero(AcceleratedMatrix{Float32,16,16,Accumulator})
    copyto!(scratch, 1 + 256 * (group - 1), 16, fragment)
    KernelInterface.barrier(KernelInterface.LOCAL_MEM_FENCE)
    @inbounds out[i] = scratch[i]
    return nothing
end

@testset "WGSL staged matrices use native subgroup offsets" begin
    args = Tuple{Lava.HeapDeviceArray{Float32,1}}
    gpu = Lava.lava_compile_gpu(staged_matrix_subgroup_offsets!, args; workgroup_size = (128, 1, 1),
                                features = Lava.TargetFeatures(webgpu = true))
    words = reinterpret(UInt32, gpu.spirv_bytes)
    staged = Lava.spirv_to_wgsl(words; matrix_subgroup_width = 64)
    @test occursin("@builtin(subgroup_id)", staged)
    @test occursin("subgroup_size != 64u", staged)
    @test occursin("diagnostic(off, chromium.subgroup_matrix_uniformity);", staged)
    @test occursin("subgroupMatrixStore(", staged)
    single = Lava.spirv_to_wgsl(words)
    @test !occursin("@builtin(subgroup_id)", single)
    @test occursin("subgroup_size != 128u", single)
end
