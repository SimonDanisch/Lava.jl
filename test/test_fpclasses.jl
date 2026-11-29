using Test, Lava, LLVM

@testset "Floating-point classification preserves IEEE bit classes" begin
    for (T, llvm_float) in ((Float16, "half"), (Float32, "float"), (Float64, "double"))
        @testset "$T" begin
            U = Base.uinttype(T)
            width = 8 * sizeof(T)
            sign = one(U) << (width - 1)
            inf = reinterpret(U, T(Inf))
            quiet_bit = reinterpret(U, floatmin(T)) >> 1
            one_bits = reinterpret(U, one(T))
            snan, qnan = inf | one(U), inf | quiet_bit
            # Keep the NaN inputs as bits because arithmetic can quiet signaling NaNs.
            samples = (snan, qnan, sign | inf, sign | one_bits, sign | one(U), sign,
                       zero(U), one(U), one_bits, inf, sign | snan, sign | qnan)
            n = length(samples)
            operand = join(("$llvm_float bitcast (i$width $bits to $llvm_float)"
                            for bits in samples), ", ")
            masks = (0, (1 << i for i in 0:9)..., 0x006, 0x3ff)
            LLVM.Context() do ctx
                intrinsic = "llvm.is.fpclass.v$(n)f$width"
                definitions = join(("""
                    define i$n @probe$mask() {
                        %lanes = call <$n x i1> @$intrinsic(<$n x $llvm_float> <$operand>, i32 $mask)
                        %bits = bitcast <$n x i1> %lanes to i$n
                        ret i$n %bits
                    }
                    """ for mask in Int.(masks)), '\n')
                ir = """
                    target datalayout = "e"
                    declare <$n x i1> @$intrinsic(<$n x $llvm_float>, i32 immarg)
                    $definitions
                    """
                LLVM.@dispose mod = parse(LLVM.Module, ir) begin
                    Lava.lower_fpclasses!(mod)
                    LLVM.verify(mod)
                    @test isempty(mod.functions[intrinsic].uses)
                    LLVM.@dispose pb = LLVM.PassBuilder() begin
                        LLVM.add!(pb, LLVM.FunctionPassManager()) do fpm
                            LLVM.add!(fpm, LLVM.InstCombinePass())
                        end
                        LLVM.run!(pb, mod)
                    end
                    for mask in Int.(masks)
                        result = first(mod.functions["probe$mask"].blocks).terminator.operands[1]
                        @test result isa LLVM.ConstantInt
                        if result isa LLVM.ConstantInt
                            @test convert(UInt, result) == (mask | ((mask & 3) << 10))
                        end
                    end
                end
            end
        end
    end
end
