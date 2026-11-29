using Test, Lava, LLVM

@testset "One-based indices into flattened workgroup memory" begin
    # Both pointers start one scalar before the allocation. The instructions
    # restore the displacement before dereferencing, as in one-based indexing.
    ir = """
        @tile = internal addrspace(3) global [16 x i32] undef, align 4

        define void @write(i32 %row, i32 %field, i32 %value) {
          %scalar = getelementptr i32, ptr addrspace(3) getelementptr (
              i32, ptr addrspace(3) @tile, i64 -1), i32 %row
          store i32 %value, ptr addrspace(3) %scalar, align 4
          %pair = getelementptr [2 x i32], ptr addrspace(3) getelementptr (
              i32, ptr addrspace(3) @tile, i64 -1), i32 %row, i32 %field
          store i32 %value, ptr addrspace(3) %pair, align 4
          ret void
        }
        """
    LLVM.Context() do _
        LLVM.@dispose mod = parse(LLVM.Module, ir) begin
            Lava.fixup_negative_wg_constexprs!(mod)
            LLVM.verify(mod)
            code = string(mod)
            @test !occursin("getelementptr (", code)
            @test count("getelementptr [16 x i32], ptr addrspace(3) @tile", code) == 2
            @test occursin(r"add i64 %\w+, -1", code)
            @test occursin(r"mul i64 %\w+, 2", code)
        end
    end
end
