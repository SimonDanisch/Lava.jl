# Run in an environment that develops this checkout and provides Mantle.
# The Vulkan loader must be able to discover lavapipe.
using Lava, Mantle, Test
include(joinpath(@__DIR__, "..", "fixtures", "memory_kernels.jl"))
include(joinpath(@__DIR__, "..", "fixtures", "workgroup_row_steps.jl"))
include(joinpath(@__DIR__, "..", "fixtures", "workgroup_whole_array_steps.jl"))

# Tell Mantle's access analysis what the LLVM memory intrinsics do to these arguments.
Mantle.argument_usage(::Type{typeof(memory_copy_bytes!)}, ::Type{<:Tuple{Any,Any,Int32,Int32,Val}}) =
    (Mantle.WRITE, Mantle.READ, Mantle.NOTOUCH, Mantle.NOTOUCH, Mantle.NOTOUCH)
Mantle.argument_usage(::Type{typeof(memory_fill_bytes!)}, ::Type{<:Tuple{Any,Int32,UInt8,UInt64,Val}}) =
    (Mantle.WRITE, Mantle.NOTOUCH, Mantle.NOTOUCH, Mantle.NOTOUCH, Mantle.NOTOUCH)
Mantle.argument_usage(::Type{typeof(memory_fill_fixed!)}, ::Type{<:Tuple{Any,Int32,UInt8}}) =
    (Mantle.WRITE, Mantle.NOTOUCH, Mantle.NOTOUCH)

@testset "Lava kernels on lavapipe" begin
    device = Mantle.Device(Mantle.VulkanAPI(); select="llvmpipe")
    @info "Lava execution test device" device=Mantle.devicename(device)

    @testset "Unaligned byte copy" begin
        input = UInt8.(7:38)
        source = Mantle.devicearray(device, input)
        for (dest_first, src_first) in ((2, 4), (6, 3), (9, 12))
            expected = fill(0xff, length(input))
            dest = Mantle.devicearray(device, expected)
            copyto!(expected, dest_first, input, src_first, 11)
            KI.@launch device numgroups=1 workgroupsize=1 memory_copy_bytes!(
                dest, source, Int32(dest_first), Int32(src_first), Val(false))
            KI.synchronize(device)
            @test Array(dest) == expected
            @test Array(source) == input
        end
    end

    @testset "Overlapping byte move in both directions" begin
        input = UInt8.(11:42)
        for (dest_first, src_first) in ((4, 2), (2, 4), (3, 3))
            data = Mantle.devicearray(device, input)
            expected = copy(input)
            copyto!(expected, dest_first, input, src_first, 13)
            KI.@launch device numgroups=1 workgroupsize=1 memory_copy_bytes!(
                data, data, Int32(dest_first), Int32(src_first), Val(true))
            KI.synchronize(device)
            @test Array(data) == expected
        end
    end

    @testset "Runtime length byte fill" begin
        input = UInt8.(31:62)
        for stride in (1, 2, 4, 8), count in (0, 1, 3)
            data = Mantle.devicearray(device, input)
            expected = copy(input)
            fill!(view(expected, 3:2 + stride * count), 0xa5)
            KI.@launch device numgroups=1 workgroupsize=1 memory_fill_bytes!(
                data, Int32(3), 0xa5, UInt64(count), Val(stride))
            KI.synchronize(device)
            @test Array(data) == expected
        end
    end

    @testset "Fixed length byte fill" begin
        input = UInt8.(31:62)
        for first in (2, 3, 8)
            data = Mantle.devicearray(device, input)
            expected = copy(input)
            fill!(view(expected, first:first + 10), 0xc7)
            KI.@launch device numgroups=1 workgroupsize=1 memory_fill_fixed!(data, Int32(first), 0xc7)
            KI.synchronize(device)
            @test Array(data) == expected
        end
    end

    @testset "Runtime indexing of private records" begin
        input = UInt16.(0x8801 .+ (1:21) .* 43)
        source = Mantle.devicearray(device, input)
        rows = UInt8[1, 2, 3, 4, 5, 6, 7, 1]
        row_indices = Mantle.devicearray(device, rows)
        for field in 1:3
            fields = Mantle.devicearray(device, fill(UInt8(field), 8))
            dest = Mantle.devicearray(device, fill(UInt16(0), 8))
            expected = [input[3 * (Int(row) - 1) + field] for row in rows]
            if field == 1
                expected .⊻= UInt16.(1:8)
            elseif field == 2
                expected .+= UInt16.(1:8)
            end
            KI.@launch device numgroups=1 workgroupsize=8 memory_private_records!(
                dest, source, row_indices, fields)
            KI.synchronize(device)
            @test Array(dest) == expected
        end
    end

    @testset "Workgroup record copy across a barrier" begin
        input = [(UInt32(i), 0x80102030 + UInt32(i), 0xf0001001 - UInt32(i)) for i in 1:16]
        source = Mantle.devicearray(device, input)
        dest = Mantle.devicearray(device, fill((0x00000000, 0x00000000, 0x00000000), 16))
        KI.@launch device numgroups=2 workgroupsize=8 memory_workgroup_records!(dest, source)
        KI.synchronize(device)
        @test Array(dest) == input[[8; 1:7; 16; 9:15]]
    end

    # The rows `test/spirv/test_workgroup_pointer_steps.jl` checks the instructions of.
    @testset "Workgroup vector rows stepped in bytes" begin
        for LD in (4, 5, 6)
            out = Mantle.devicearray(device, fill(-7f0, 64LD))
            KI.@launch device numgroups=1 workgroupsize=64 workgroup_row_steps!(out, Val(LD))
            KI.synchronize(device)
            @test Array(out) == row_steps_expected(LD)

            out = Mantle.devicearray(device, fill(-7f0, 128LD))
            KI.@launch device numgroups=1 workgroupsize=64 workgroup_staging_rows!(out, Int32(3), Val(LD))
            KI.synchronize(device)
            @test Array(out) == [row_steps_expected(LD, 2000); row_steps_expected(LD, 2500)]
        end
    end

    # The stores `test/spirv/test_workgroup_pointer_steps.jl` checks the instructions of.
    @testset "Workgroup stores one whole array step off" begin
        for shift in (1, 5, 64)
            out = Mantle.devicearray(device, fill(Int32(-7), 64))
            KI.@launch device numgroups=1 workgroupsize=64 workgroup_tail_writes!(out, Int32(shift))
            KI.synchronize(device)
            @test Array(out) == tail_writes_expected(shift)
        end
    end
end
