# A device address computed as an integer (`Ptr{T}(UInt64(p) + bytes)`, MantleBLAS's
# shifted copy bases) reaches the module as `inttoptr i64 ... to ptr`, which
# `fix_inttoptr_addrspace!` makes an addrspace(1) (PhysicalStorageBuffer) pointer. It
# replaced the pointer's uses by a value of another type: a GEP on it kept its
# addrspace(0) result, and the module printed `getelementptr i8, ptr addrspace(1) %b`
# with `load <4 x float>, ptr %g`, which LLVM's parser rejects (MantleBLAS's
# structurization test reads Lava's pass dumps back). The GEPs are now rebuilt on the
# addrspace(1) pointer, down a chain of them.

using Test
using Lava
using LLVM

const _IR_INTTOPTR_GEP_CHAIN = """
define void @main(i64 %base, i64 %step, i64 %off, ptr addrspace(1) %out) {
entry:
  %shifted = add i64 %base, %step
  %p = inttoptr i64 %shifted to ptr
  %g = getelementptr i8, ptr %p, i64 %off
  %h = getelementptr inbounds <4 x float>, ptr %g, i64 1
  %v = load <4 x float>, ptr %h, align 16
  %w = load float, ptr %g, align 4
  %x = extractelement <4 x float> %v, i32 0
  %y = fadd float %x, %w
  store float %y, ptr addrspace(1) %out, align 4
  ret void
}
"""

@testset "inttoptr address space through GEP chains" begin
    LLVM.Context() do ctx
        mod = parse(LLVM.Module, _IR_INTTOPTR_GEP_CHAIN)
        Lava.fix_inttoptr_addrspace!(mod)
        fn = LLVM.functions(mod)["main"]
        insts = [i for b in LLVM.blocks(fn) for i in LLVM.instructions(b)]
        geps = filter(i -> i isa LLVM.GetElementPtrInst, insts)
        @test length(geps) == 2
        @test all(g -> LLVM.addrspace(LLVM.value_type(g)) == 1, geps)
        @test all(g -> LLVM.addrspace(LLVM.value_type(LLVM.operands(g)[1])) == 1, geps)
        @test LLVM.API.LLVMIsInBounds(last(geps)) == 1 && LLVM.API.LLVMIsInBounds(first(geps)) == 0
        loads = filter(i -> i isa LLVM.LoadInst, insts)
        @test all(l -> LLVM.addrspace(LLVM.value_type(LLVM.operands(l)[1])) == 1, loads)
        @test !any(i -> i isa LLVM.IntToPtrInst && LLVM.addrspace(LLVM.value_type(i)) == 0, insts)
        # Consistent types: the module verifies and its text parses back.
        @test (LLVM.verify(mod); true)
        @test parse(LLVM.Module, string(mod)) isa LLVM.Module
    end
end
