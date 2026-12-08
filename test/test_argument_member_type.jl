# `typeat` (passes/argument_merges.jl) finds the member of a merged argument's type that
# starts at a byte offset. Inside an array member it stepped into `eltype(T)`, which is
# Base's generic `Any` for an `LLVM.ArrayType` (LLVM.jl names it `element_type`), so any
# offset past the first element of an array member threw a MethodError.

using Test, Lava
import Lava: LLVM

@testset "argument member type at a byte offset" begin
    LLVM.Context() do ctx
        dl = LLVM.DataLayout("e-p:64:64-i64:64-n32:64")
        i32 = LLVM.Int32Type(); f32 = LLVM.FloatType()
        arr = LLVM.ArrayType(f32, 4)
        T = LLVM.StructType([i32, arr])
        typeat = Lava.typeat
        @test typeat(T, 0, dl) == T
        @test typeat(T, 4, dl) == arr
        @test typeat(T, 8, dl) == f32
        @test typeat(T, 16, dl) == f32
        @test typeat(arr, 12, dl) == f32
        nested = LLVM.ArrayType(LLVM.StructType([i32, f32]), 3)
        @test typeat(nested, 12, dl) == f32
        @test_throws ErrorException typeat(T, 2, dl)
    end
end
