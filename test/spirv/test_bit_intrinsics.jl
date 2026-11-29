# Tier 1: byte swap and bit reverse at every integer width.
#
# `llvm.bswap` had no lowering at all, and LLVM forms one from byte-shuffling code
# of its own accord: Hikari's Sobol sampler failed to compile on every Vulkan
# device. `llvm.bitreverse` was `OpBitReverse` at any width, which Vulkan allows
# on 32-bit integers only (VUID-RuntimeSpirv-None-10824), so `bitreverse` of a
# `UInt16` or a `UInt64` failed validation. The values are checked on a device by
# Mantle's `test_bit_intrinsics.jl`.

using Test
if !@isdefined(SPIRVTestUtils)
    include(joinpath(@__DIR__, "..", "spirv_test_utils.jl"))
end
import .SPIRVTestUtils: check, check_not, compile_and_disasm

function bswap_kernel(A, B)
    i = Lava.lava_global_invocation_id_x()
    @inbounds B[i] = bswap(A[i])
    return nothing
end

function bitreverse_kernel(A, B)
    i = Lava.lava_global_invocation_id_x()
    @inbounds B[i] = bitreverse(A[i])
    return nothing
end

function bit_counts!(leading, trailing, population, input)
    i = Lava.lava_global_invocation_id_x()
    @inbounds begin
        x = input[i]
        leading[i] = leading_zeros(x)
        trailing[i] = trailing_zeros(x)
        population[i] = count_ones(x)
    end
    return nothing
end

@generated function funnel_shift(::Val{direction}, a::UInt32, b::UInt32,
                                 shift::UInt32) where {direction}
    intrinsic = "llvm.$direction.i32"
    ir = """
        declare i32 @$intrinsic(i32, i32, i32)
        define i32 @entry(i32 %a, i32 %b, i32 %shift) {
            %r = call i32 @$intrinsic(i32 %a, i32 %b, i32 %shift)
            ret i32 %r
        }
        """
    return :(Base.llvmcall(($ir, "entry"), UInt32, Tuple{UInt32,UInt32,UInt32}, a, b, shift))
end

function funnel_shift_kernel!(out, a, b, shift, direction)
    i = Lava.lava_global_invocation_id_x()
    @inbounds out[i] = funnel_shift(direction, a[i], b[i], shift[i])
    return nothing
end

@testset "Bit intrinsics" begin
    for T in (UInt16, UInt32, UInt64)
        tt = Tuple{Lava.LavaDeviceArray{T, 1}, Lava.LavaDeviceArray{T, 1}}
        @testset "bswap of a $T is shifts and masks" begin
            d, _ = compile_and_disasm(bswap_kernel, tt)   # validated by spirv-val
            check(d, "OpShiftLeftLogical")
            check(d, "OpShiftRightLogical")
            check(d, "OpBitwiseAnd")
        end
        @testset "bitreverse of a $T reverses 32-bit integers only" begin
            d, _ = compile_and_disasm(bitreverse_kernel, tt)   # validated by spirv-val
            check(d, "OpBitReverse")
        end
    end
end

@testset "Bit counts respect the operand width" begin
    counts = Lava.LavaDeviceArray{Int32,1}
    for T in (UInt8, UInt16, UInt32, UInt64)
        input = Lava.LavaDeviceArray{T,1}
        d, _ = compile_and_disasm(bit_counts!, Tuple{counts,counts,counts,input})
        halves = T === UInt64 ? 2 : 1
        @test count(r"OpExtInst %uint %\w+ FindUMsb ", d) == halves
        @test count(r"OpExtInst %uint %\w+ FindILsb ", d) == halves
        @test count("OpBitCount %uint ", d) == halves
    end
end

@testset "Funnel shifts bound both shift counts and handle zero" begin
    a = Lava.LavaDeviceArray{UInt32,1}
    for direction in (Val(:fshl), Val(:fshr))
        d, _ = compile_and_disasm(funnel_shift_kernel!, Tuple{a,a,a,a,typeof(direction)})
        @test count("OpUMod %uint ", d) == 2
        @test occursin("OpShiftLeftLogical %uint ", d)
        @test occursin("OpShiftRightLogical %uint ", d)
        @test occursin("OpSelect %uint ", d)
    end
end
