# Values of isbits-union type returned from a function.
#
# Julia returns one as `{ ptr, i8 }`: the address of a boxed value, or null, and the
# selector byte, while the bits go to the `union_bytes_return` buffer the caller passes.
# Nothing is boxed on the device, so the pointer is null in every return, but the callee
# picks the whole pair, `select i1 %c, { ptr, i8 } { ptr null, i8 1 }, { ptr, i8 } { ptr null, i8 2 }`
# (or a phi of them), and the caller tests the pointer against null. InstCombine does not
# fold an `extractvalue` through a choice with more than one use, so the pair reached the
# emitter, whose struct cannot hold a pointer without a storage class.

"""
    union_return(ty::LLVM.LLVMType) -> Bool

Whether a function returning `ty` returns an isbits union, as Julia's `{ ptr, i8 }`. Such
a function is inlined into its callers, where the box pointer folds away.
"""
union_return(::LLVM.LLVMType) = false
function union_return(ty::LLVM.StructType)
    fields = LLVM.elements(ty)
    return length(fields) == 2 && fields[1] isa LLVM.PointerType && fields[2] == LLVM.Int8Type()
end

"""
    choose_field(b::LLVM.IRBuilder, choice, i) -> LLVM.Value

Field `i` of the aggregate the select or phi `choice` picks, as the same choice among the
fields. Fields of constant aggregates fold to constants.
"""
function choose_field(b::LLVM.IRBuilder, choice::LLVM.SelectInst, i::Integer)
    c, t, f = LLVM.operands(choice)[1:3]
    LLVM.position!(b, LLVM.before(choice))
    return LLVM.select!(b, c, LLVM.extract_value!(b, t, i), LLVM.extract_value!(b, f, i))
end

function choose_field(b::LLVM.IRBuilder, choice::LLVM.PHIInst, i::Integer)
    incoming = collect(LLVM.incoming(choice))
    fields = map(incoming) do (value, block)
        LLVM.position!(b, LLVM.before(LLVM.terminator(block)))
        LLVM.extract_value!(b, value, i)
    end
    LLVM.position!(b, LLVM.before(choice))
    phi = LLVM.phi!(b, LLVM.value_type(first(fields)))
    append!(LLVM.incoming(phi), [(field, block) for (field, (_, block)) in zip(fields, incoming)])
    return phi
end

"""
    split_aggregate_choices!(mod::LLVM.Module) -> Int

Rewrite each `extractvalue` of a select or phi of aggregates into a choice among the
fields, so that a field every alternative agrees on folds to that value (the null box
pointer of a union return). Returns the number of `extractvalue`s rewritten; InstCombine
afterwards removes the dead aggregates.
"""
function split_aggregate_choices!(mod::LLVM.Module)
    rewritten = 0
    LLVM.IRBuilder() do b
        for fn in LLVM.functions(mod), block in LLVM.blocks(fn), inst in collect(LLVM.instructions(block))
            inst isa LLVM.ExtractValueInst || continue
            aggregate = LLVM.operands(inst)[1]
            aggregate isa Union{LLVM.SelectInst,LLVM.PHIInst} || continue
            LLVM.API.LLVMGetNumIndices(inst) == 1 || continue
            field = choose_field(b, aggregate, unsafe_load(LLVM.API.LLVMGetIndices(inst)))
            LLVM.replace_uses!(inst, field)
            LLVM.erase!(inst)
            rewritten += 1
        end
    end
    return rewritten
end
