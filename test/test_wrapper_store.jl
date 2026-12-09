# A value stored into an element that only wraps its type ([1 x T], {T}), at that element's byte
# offset: a closure captured by a KernelAbstractions kernel (WaterLily). fix_alloca_type_mismatched_stores!
# bitcast the value to the wrapper, an aggregate bitcast LLVM rejects and SPIR-V emits as an invalid
# `OpBitcast %[1 x T] %T`; it now indexes into the wrapper and stores the value as it is.
using LLVM, Lava, Test

@testset "a store into a one-element wrapper indexes into it" begin
    LLVM.Context() do _
        mod = parse(LLVM.Module, """
            target datalayout = "e-i64:64-i128:128-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
            target triple = "spirv64-unknown-unknown-unknown"
            define float @main(float %x, float %y) {
            entry:
              %a = alloca { i64, [1 x { float, float }] }, align 8
              %v0 = insertvalue { float, float } undef, float %x, 0
              %v = insertvalue { float, float } %v0, float %y, 1
              %p = getelementptr i8, ptr %a, i64 8
              store { float, float } %v, ptr %p
              %q = getelementptr { i64, [1 x { float, float }] }, ptr %a, i32 0, i32 1, i32 0, i32 1
              %r = load float, ptr %q
              ret float %r
            }
            """)
        Lava.fix_alloca_type_mismatched_stores!(mod, LLVM.datalayout(mod))
        @test LLVM.verify(mod) === nothing
        f = LLVM.functions(mod)["main"]
        insts = [i for b in LLVM.blocks(f) for i in LLVM.instructions(b)]
        @test !any(i -> i isa LLVM.BitCastInst, insts)
        store = only(filter(i -> i isa LLVM.StoreInst, insts))
        gep = LLVM.operands(store)[2]
        @test gep isa LLVM.GetElementPtrInst && startswith(LLVM.name(gep), "store_fix_gep")
        # field 1 of the alloca, then element 0 of the wrapper
        @test [convert(Int, o) for o in LLVM.operands(gep)[2:end]] == [0, 1, 0]
        @test LLVM.value_type(LLVM.operands(store)[1]) == LLVM.StructType([LLVM.FloatType(), LLVM.FloatType()])
    end
end
