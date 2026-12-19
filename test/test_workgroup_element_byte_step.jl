# A byte step off a pointer to one element of a workgroup array whose elements are
# arrays themselves, a tile of two-field structs. LLVM's LICM leaves the row's typed
# step `gep [2 x float], tile, row` outside a loop and steps it by `column * 32` bytes
# inside (GPUArrays' coalesced matmul on a struct element type). The bytes were taken
# for an index into the two floats of that one element: `tile[row][column * 8]`, which
# a Vulkan driver adds up to the right address and WGSL clamps to the second float.
using LLVM, Lava, Test

@testset "a byte step off a workgroup array element moves to another element" begin
    LLVM.Context() do _
        mod = parse(LLVM.Module, """
            @tile = internal addrspace(3) global [16 x [2 x float]] undef, align 4
            @index = internal addrspace(3) global [2 x i32] undef, align 4
            define void @main() {
            entry:
              %rowptr = getelementptr [2 x i32], ptr addrspace(3) @index, i64 0, i64 0
              %row32 = load i32, ptr addrspace(3) %rowptr
              %row = zext i32 %row32 to i64
              %colptr = getelementptr [2 x i32], ptr addrspace(3) @index, i64 0, i64 1
              %col32 = load i32, ptr addrspace(3) %colptr
              %col = zext i32 %col32 to i64
              %element = getelementptr [2 x float], ptr addrspace(3) @tile, i64 %row
              %columnbytes = shl nuw nsw i64 %col, 5
              %first = getelementptr inbounds nuw i8, ptr addrspace(3) %element, i64 %columnbytes
              store float 1.0, ptr addrspace(3) %first, align 4
              %secondbytes = or disjoint i64 %columnbytes, 4
              %second = getelementptr i8, ptr addrspace(3) %element, i64 %secondbytes
              store float 2.0, ptr addrspace(3) %second, align 4
              ret void
            }
            """)
        @test LLVM.verify(mod) === nothing
        bytes, _ = Lava.emit_spirv_from_llvm(mod, "main", (64, 1, 1))
        @test Lava.validate_spirv(bytes) === nothing
        dis = Lava.disassemble_spirv(bytes)
        # The step is in whole elements, 8 bytes each, and the float is picked by a constant.
        @test occursin(r"OpSDiv %ulong %\d+ %ulong_8", dis)
        @test !occursin(r"OpSDiv %ulong %\d+ %ulong_4", dis)
        floats = filter(l -> occursin("OpAccessChain %_ptr_Workgroup_float", l), split(dis, '\n'))
        @test length(floats) == 2
        @test all(l -> endswith(l, "%uint_0") || endswith(l, "%uint_1"), floats)
    end
end
