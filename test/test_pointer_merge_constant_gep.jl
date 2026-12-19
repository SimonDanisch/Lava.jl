# A select between two elements of one workgroup array, both constant: each is the
# constant expression `getelementptr ([N x T], @array, 0, i)`. WGSL has no pointer
# to select, so `index_pointer_phis!` selects the index. It asked the array type for
# its element type with `eltype`, which LLVM.jl 10 answers with `Any`, and every
# WebGPU kernel with such a select failed to compile.
using Test, Lava, LLVM

@testset "a select of constant array elements becomes a select of the index" begin
    LLVM.Context() do ctx
        mod = parse(LLVM.Module, """
            @tile = internal addrspace(3) global [4 x float] zeroinitializer

            define float @pick(i1 %second) {
            entry:
              %p = select i1 %second, ptr addrspace(3) getelementptr inbounds ([4 x float], ptr addrspace(3) @tile, i64 0, i64 2), ptr addrspace(3) getelementptr inbounds ([4 x float], ptr addrspace(3) @tile, i64 0, i64 1)
              %v = load float, ptr addrspace(3) %p
              ret float %v
            }
            """)
        @test Lava.index_pointer_phis!(LLVM.functions(mod)["pick"]) == 1
        LLVM.verify(mod)
        text = string(mod)
        @test !occursin("select i1 %second, ptr", text)
        @test occursin("select i1 %second, i64 2, i64 1", text)
        @test occursin(r"getelementptr float, ptr addrspace\(3\) @tile, i64 %idx\.select", text)
    end
end

# `i == 1 ? a[i] : a[i - 1]` on a workgroup array: LLVM folds the first arm to the
# array itself, which is its element 0 without a `getelementptr`.
@testset "a select of an array and one of its elements becomes a select of the index" begin
    LLVM.Context() do ctx
        mod = parse(LLVM.Module, """
            @tile = internal addrspace(3) global [4 x float] zeroinitializer

            define float @clamped(i1 %first, i64 %i) {
            entry:
              %left = getelementptr inbounds float, ptr addrspace(3) @tile, i64 %i
              %p = select i1 %first, ptr addrspace(3) @tile, ptr addrspace(3) %left
              %v = load float, ptr addrspace(3) %p
              ret float %v
            }
            """)
        @test Lava.index_pointer_phis!(LLVM.functions(mod)["clamped"]) == 1
        LLVM.verify(mod)
        text = string(mod)
        @test !occursin("select i1 %first, ptr", text)
        @test occursin("select i1 %first, i64 0, i64 %i", text)
    end
end
