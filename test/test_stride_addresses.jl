# Stride addresses: `getelementptr [N x i8], ptr %base, i64 %i`, the address of an
# element that only says how far apart the elements are. Julia 1.14 addresses the
# elements behind a `Ptr{T}` this way, where earlier releases named `T`, and LLVM 23's
# InstCombine rewrites an address that names its element to it. Read as "a pointer to
# bytes, aligned to 1", every `Float32` of a struct array was loaded as four bytes.
#
# Written as LLVM IR, so every Julia release checks it.
using LLVM, Lava, Test

stride_test_geps(mod) = Dict(LLVM.name(inst) => inst for f in LLVM.functions(mod) for bb in LLVM.blocks(f)
                             for inst in LLVM.instructions(bb) if inst isa LLVM.GetElementPtrInst)
stride_test_source(gep) = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(gep))

@testset "stride addresses" begin
    @testset "an element accessed with one type gets its type back" begin
        LLVM.Context() do _
            mod = parse(LLVM.Module, """
                define float @main(ptr %base, i64 %i) {
                  ; an array of Float32, indexed from one
                  %element = getelementptr inbounds [4 x i8], ptr %base, i64 %i
                  %before = getelementptr inbounds i8, ptr %element, i64 -4
                  %a = load float, ptr %before, align 1
                  ; an array of structs: two of its fields
                  %struct = getelementptr inbounds [16 x i8], ptr %base, i64 %i
                  %b = load float, ptr %struct, align 1
                  %field = getelementptr inbounds i8, ptr %struct, i64 12
                  %c = load float, ptr %field, align 1
                  ; memory of the kernel's own
                  %own = alloca [8 x float]
                  %slot = getelementptr inbounds [4 x i8], ptr %own, i64 %i
                  %d = load float, ptr %slot, align 4
                  %ab = fadd float %a, %b
                  %cd = fadd float %c, %d
                  %sum = fadd float %ab, %cd
                  ret float %sum
                }
                """)
            @test Lava.type_stride_geps!(mod)
            @test LLVM.verify(mod) === nothing
            geps = stride_test_geps(mod)
            float = LLVM.FloatType()
            @test stride_test_source(geps["element"]) == float
            @test stride_test_source(geps["before"]) == float
            @test convert(Int, LLVM.operands(geps["before"])[2]) == -1
            @test stride_test_source(geps["struct"]) == LLVM.ArrayType(LLVM.Int8Type(), 16)
            @test stride_test_source(geps["slot"]) == LLVM.ArrayType(LLVM.Int8Type(), 4)
            # nothing left to do
            @test !Lava.type_stride_geps!(mod)
        end
    end

    @testset "the stride and the byte give the alignment" begin
        LLVM.Context() do _
            mod = parse(LLVM.Module, """
                define void @main(ptr %base, i64 %i, i64 %j, i64 %address) {
                  %element = getelementptr [16 x i8], ptr %base, i64 %i
                  %field = getelementptr [16 x i8], ptr %base, i64 %i, i64 12
                  %odd_field = getelementptr [16 x i8], ptr %base, i64 %i, i64 5
                  %any_byte = getelementptr [16 x i8], ptr %base, i64 %i, i64 %j
                  %three_floats = getelementptr [12 x i8], ptr %base, i64 %i
                  %step = getelementptr i8, ptr %element, i64 8
                  %lane = getelementptr [4 x i8], ptr %step, i64 %j
                  %odd = getelementptr i8, ptr %base, i64 1
                  %from_odd = getelementptr [16 x i8], ptr %odd, i64 %i
                  %bytes = getelementptr { float, [16 x i8] }, ptr %base, i64 %i, i32 1
                  %in_bytes = getelementptr [16 x i8], ptr %bytes, i64 0, i64 4
                  %sum = add i64 %address, 6
                  %made = inttoptr i64 %sum to ptr
                  %from_made = getelementptr [8 x i8], ptr %made, i64 %i
                  %typed = getelementptr float, ptr %base, i64 %i
                  ret void
                }
                """)
            geps = stride_test_geps(mod)
            alignment(name) = Lava.stride_alignment(geps[name])
            @test alignment("element") == 16
            @test alignment("field") == 4
            @test alignment("odd_field") == 1
            @test alignment("three_floats") == 4
            # a constant step from an element, and lanes from there
            @test alignment("lane") == 4
            # no more aligned than the pointer the elements are counted from
            @test alignment("from_odd") == 1
            @test alignment("in_bytes") == 1
            @test alignment("from_made") == 2
            # not stride addresses: the other checks decide
            @test alignment("any_byte") === nothing
            @test alignment("step") === nothing
            @test alignment("typed") === nothing
        end
    end

    @testset "an aligned field of a struct element is one load" begin
        LLVM.Context() do _
            mod = parse(LLVM.Module, """
                @out = internal addrspace(3) global [64 x float] undef
                define void @main() {
                entry:
                  %address_buffer = alloca i64
                  store i64 4096, ptr %address_buffer
                  %address = load i64, ptr %address_buffer
                  %table = inttoptr i64 %address to ptr addrspace(1)
                  %element = getelementptr inbounds [16 x i8], ptr addrspace(1) %table, i64 %address
                  %x = load float, ptr addrspace(1) %element, align 1
                  %field = getelementptr inbounds [16 x i8], ptr addrspace(1) %table, i64 %address, i64 12
                  %y = load float, ptr addrspace(1) %field, align 1
                  %odd_field = getelementptr inbounds [16 x i8], ptr addrspace(1) %table, i64 %address, i64 6
                  %z = load float, ptr addrspace(1) %odd_field, align 1
                  %xy = fadd float %x, %y
                  %sum = fadd float %xy, %z
                  %o = getelementptr [64 x float], ptr addrspace(3) @out, i64 0, i64 0
                  store float %sum, ptr addrspace(3) %o
                  ret void
                }
                """)
            @test LLVM.verify(mod) === nothing
            bytes, _ = Lava.emit_spirv_from_llvm(mod, "main", (64, 1, 1))
            @test Lava.validate_spirv(bytes) === nothing
            d = Lava.disassemble_spirv(bytes)
            @test count(r"OpLoad %float %\d+ Aligned\|NonPrivatePointer 4", d) == 2
            # the field at byte 6 is not aligned for a Float32: byte by byte, as before
            @test count(r"OpLoad %uchar %\d+ Aligned\|NonPrivatePointer 1", d) == 4
        end
    end
end
