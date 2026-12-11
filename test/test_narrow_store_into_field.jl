# A store narrower than the scalar field it lands in, in a struct local. SPIR-V stores
# whole members, so `decompose_typepun_gep_loads!` turns it into a read-modify-write of the
# field: keep the bits the store leaves alone, OR the stored value into the rest.
#
# It kept all but one byte, whatever the store's width, and it left a store through a byte
# GEP to the emitter unless it was one byte wide. Both reach a pointer that LLVM copies in
# 4-byte pieces: DNNKernels' `q4k_quantize_kernel!` copies its weight array into a closure,
# the low half through a typed GEP, the high half through `gep i8, ..., 20`. The pointer
# came out with 24 stale bits in its low half and its high half never written, and
# lavapipe segfaulted on the address. It showed once kernels read their arguments in place
# (Lava 0.1.1): the copy had been of SROA'd scalars before.
#
# The pass's results run in LLVM's interpreter, against the bits the stores must leave.

using Test, Lava, LLVM

const NARROW_STORE_IR = """
define i64 @low32(i64 %init, i32 %x) {
entry:
  %s = alloca { i64, i64 }, align 8
  %f0 = getelementptr { i64, i64 }, ptr %s, i32 0, i32 0
  store i64 %init, ptr %f0
  store i32 %x, ptr %f0
  %v = load i64, ptr %f0
  ret i64 %v
}
define i64 @mid16(i64 %init, i16 %y) {
entry:
  %s = alloca { i64 }, align 8
  %f0 = getelementptr { i64 }, ptr %s, i32 0, i32 0
  store i64 %init, ptr %f0
  %w1 = getelementptr [2 x i32], ptr %s, i32 0, i32 1
  store i16 %y, ptr %w1
  %v = load i64, ptr %f0
  ret i64 %v
}
define i64 @high32(i64 %init, i32 %x) {
entry:
  %s = alloca { i64, i64 }, align 8
  %f0 = getelementptr { i64, i64 }, ptr %s, i32 0, i32 0
  store i64 %init, ptr %f0
  %b4 = getelementptr inbounds i8, ptr %s, i64 4
  store i32 %x, ptr %b4
  %v = load i64, ptr %f0
  ret i64 %v
}
define i64 @byte2(i64 %init, i16 %y) {
entry:
  %s = alloca { i64, i64 }, align 8
  %f1 = getelementptr { i64, i64 }, ptr %s, i32 0, i32 1
  store i64 %init, ptr %f1
  %b10 = getelementptr inbounds i8, ptr %s, i64 10
  store i16 %y, ptr %b10
  %v = load i64, ptr %f1
  ret i64 %v
}
define i64 @wholefield(i64 %init, i64 %z) {
entry:
  %s = alloca { i64, i64 }, align 8
  %f1 = getelementptr { i64, i64 }, ptr %s, i32 0, i32 1
  store i64 %init, ptr %f1
  %b8 = getelementptr inbounds i8, ptr %s, i64 8
  store i64 %z, ptr %b8
  %v = load i64, ptr %f1
  ret i64 %v
}
"""

"""`name` of `NARROW_STORE_IR` after the pass: its result for `(init, x)` and its body."""
function narrowstore(name, init::UInt64, x::Integer, width::Int)
    LLVM.Context() do _
        mod = parse(LLVM.Module, NARROW_STORE_IR)
        Lava.decompose_typepun_gep_loads!(mod, LLVM.DataLayout("e-p:64:64-i64:64-n32:64"))
        @test LLVM.verify(mod) === nothing
        body = string(LLVM.functions(mod)[name])
        LLVM.Interpreter(mod) do ee
            args = [LLVM.GenericValue(LLVM.Int64Type(), init), LLVM.GenericValue(LLVM.IntType(width), x)]
            result = LLVM.API.LLVMRunFunction(ee, LLVM.functions(mod)[name], length(args), [a.ref for a in args])
            (; value = convert(UInt64, LLVM.GenericValue(result)), body)
        end
    end
end

@testset "a narrow store into a wider field" begin
    init = 0x1122334455667788
    # Through a GEP typed by a wider member: a read-modify-write that keeps what is not stored.
    @test narrowstore("low32", init, 0xaabbccdd, 32).value == 0x11223344aabbccdd
    @test narrowstore("mid16", init, 0xeeff, 16).value == 0x1122eeff55667788
    # Through a byte GEP inside one field: the same read-modify-write. A store left there
    # is right in LLVM, so the interpreter cannot tell; the emitter can only store whole
    # members, so the store must be gone.
    for (name, x, width, want) in (("high32", 0xaabbccdd, 32, 0xaabbccdd55667788),
                                   ("byte2", 0xeeff, 16, 0x11223344eeff7788))
        r = narrowstore(name, init, x, width)
        @test r.value == want
        @test occursin("typepun_mask", r.body)
        @test !occursin(Regex("store i$width %[xy], ptr %b"), r.body)
    end
    # A byte GEP store that covers a whole field stays a store of that field.
    r = narrowstore("wholefield", init, 0x0102030405060708, 64)
    @test r.value == 0x0102030405060708
    @test !occursin("typepun_mask", r.body)
end
